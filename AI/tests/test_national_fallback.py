"""International fallbacks must not masquerade as validated national extensions."""
import json
from unittest import TestCase
from unittest.mock import Mock

from AI.tariff import classify_item, enforce_tariff_minimum, format_classified_item, invoice_national_code, validate_selection


class NationalFallbackTests(TestCase):
    def test_eight_digits_excludes_separators_and_preserves_leading_zero(self):
        field = "destination_country_hts_code"
        self.assertIsNone(invoice_national_code({field: "0123.45.6"}, field, "NZ"))
        self.assertEqual(invoice_national_code({field: "0123.45.67"}, field, "NZ"), "0123.45.67")
        item = enforce_tariff_minimum({"hs_code": "012345", "hs6_code": "012345",
                                      field: "0123.45.67", "destination_tariff_code": "0123.45.67"})
        self.assertEqual(item["hs_code"], "012345")
        self.assertEqual(item["hs6_code"], "012345")
        self.assertEqual(item[field], "0123.45.67")
        self.assertNotIn("needs_review", item)

    def test_seven_digit_catalog_candidate_is_rejected(self):
        hs6, destination, _, review, _ = validate_selection(
            {"hs6": "012345", "destination_national_code": "0123456"}, None,
            [{"hs_code": "012345"}],
            [{"hs6": "012345", "jurisdiction": "NZ", "national_code": "0123456"}], [],
        )
        self.assertEqual(hs6, "012345")
        self.assertIsNone(destination)
        self.assertTrue(review)

    def matches(self, **changes):
        return {"hs_candidates": [{"hs_code": "321519", "description": "Non-black printing ink",
                                    "parent_description": "Printing ink"}],
                "origin_candidates": [], "destination_candidates": [],
                "origin_iso": None, "destination_iso": None, "source": "catalog + DB",
                "hs_selection": {"hs6": "321519", "confidence": "HIGH", "needs_review": False,
                                 "classification_reason": "Non-black printing ink"}, **changes}

    def test_missing_countries_use_hs6_with_fallback_provenance(self):
        generate = Mock()
        result = classify_item({"product_description": "Magenta printing ink"}, {}, self.matches(), generate)
        for field in ("manufacturing_country_hts_code", "destination_country_hts_code", "destination_tariff_code"):
            self.assertEqual(result[field], "321519")
        self.assertEqual(result["manufacturing_country_hts_source"], "hs6_fallback")
        self.assertEqual(result["destination_country_hts_source"], "hs6_fallback")
        self.assertTrue(result["needs_review"])
        self.assertEqual(result["hs6_code"], "321519")
        self.assertEqual(result["hs_code"], "321519")
        generate.assert_not_called()

    def test_printed_heading_remains_evidence_without_inventing_digits(self):
        matches = self.matches(hs_candidates=[], hs_selection=None)
        result = classify_item({"hs_code": "3215", "product_description": "Ink"}, {}, matches, Mock())
        self.assertEqual(result["manufacturing_country_hts_code"], "3215")
        self.assertEqual(result["destination_country_hts_code"], "3215")
        self.assertEqual(result["destination_country_hts_source"], "hs4_fallback")
        self.assertIsNone(result["hs6_code"])
        self.assertEqual(result["invoice_tariff_codes"]["hs_code"], "3215")

    def test_printed_eight_digit_hs_keeps_all_digits(self):
        result = classify_item({"hs_code": "0123.45.67"}, {},
                               self.matches(hs_candidates=[], hs_selection=None), Mock())
        self.assertEqual(result["hs_code"], "01234567")
        self.assertEqual(result["destination_country_hts_code"], "012345")

    def test_cached_item_keeps_valid_national_code_and_nonblank_description(self):
        result = format_classified_item({
            "hs6_code": "321519", "destination_country_hts_code": "3215190000A",
            "hts_destination_iso": "NZ", "manufacturing_country_hts_code": "3215190",
            "simplified_description": "  ", "product_description": " Magenta printing ink ",
        })
        self.assertEqual(result["destination_country_hts_code"], "3215190000A")
        self.assertEqual(result["manufacturing_country_hts_code"], "321519")
        self.assertEqual(result["manufacturing_country_hts_source"], "hs6_fallback")
        self.assertEqual(result["simplified_description"], "Magenta printing ink")
        self.assertEqual(format_classified_item(dict(result)), result)
        self.assertEqual(format_classified_item({})["simplified_description"], "Description unavailable")

    def test_no_supported_hs_or_sku_as_hs_keeps_null(self):
        for item in ({"product_description": "Unknown"}, {"sku_code": "321519", "hs_code": "321519"}):
            with self.subTest(item=item):
                result = classify_item(item, {}, self.matches(hs_candidates=[], hs_selection=None), Mock())
                self.assertIsNone(result["manufacturing_country_hts_code"])
                self.assertIsNone(result["destination_country_hts_code"])

    def test_other_candidate_is_selected_and_missing_origin_uses_hs6(self):
        matches = self.matches(destination_iso="NZ", destination_candidates=[{
            "jurisdiction": "NZ", "hs6": "321519", "national_code": "3215190000A", "title": "Others"}])
        generate = Mock(return_value=json.dumps({"hs6": "321519", "origin_national_code": None,
            "destination_national_code": "3215190000A", "confidence": "MEDIUM", "needs_review": False,
            "classification_reason": "Residual national category under non-black printing inks"}))
        result = classify_item({"product_description": "Magenta printing ink"}, {"destination_country": "NZ"}, matches, generate)
        self.assertEqual(result["destination_country_hts_code"], "3215190000A")
        self.assertEqual(result["destination_country_hts_source"], "catalog + DB")
        self.assertEqual(result["manufacturing_country_hts_code"], "321519")
        self.assertTrue(result["needs_review"])
        data = json.loads(generate.call_args.args[0][1]["content"])
        self.assertEqual(data["destination_candidates"][0]["title"], "Others")

    def test_valid_printed_national_code_is_not_shortened_by_fallback(self):
        matches = self.matches(origin_iso="JP", destination_iso=None)
        result = classify_item({"product_description": "Ink", "country_of_manufacture": "JP",
                               "manufacturing_country_hts_code": "3215190000"}, {}, matches, Mock())
        self.assertEqual(result["manufacturing_country_hts_code"], "3215190000")
        self.assertEqual(result["manufacturing_country_hts_source"], "invoice")
        self.assertEqual(result["destination_country_hts_code"], "321519")

    def test_invalid_national_code_uses_hs6_fallback(self):
        matches = self.matches(destination_iso="NZ", destination_candidates=[{
            "jurisdiction": "NZ", "hs6": "321519", "national_code": "3215190000A", "title": "Other"}])
        generate = Mock(return_value=json.dumps({"hs6": "321519", "destination_national_code": "9999990000",
            "origin_national_code": None, "confidence": "HIGH", "needs_review": False}))
        result = classify_item({"product_description": "Ink"}, {"destination_country": "NZ"}, matches, generate)
        self.assertEqual(result["destination_country_hts_code"], "321519")
        self.assertEqual(result["destination_country_hts_source"], "hs6_fallback")
        self.assertTrue(result["needs_review"])
