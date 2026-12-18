"""Invoice extraction contract shared by the prompt and validator."""
from copy import deepcopy


ORDER_FIELDS = (
    "company_name company_address invoice_number invoice_date purchase_order_number "
    "currency payment_terms inco_terms tax_id tracking_number shipper_company "
    "shipper_email shipper_phone_number shipper_country shipper_state shipper_city "
    "shipper_zipcode shipper_address1 shipper_address2 receiver_company receiver_firstname "
    "receiver_lastname receiver_phone_number receiver_country receiver_state receiver_city "
    "receiver_zipcode receiver_address1 receiver_address2 receiver_email weight "
    "package_count total_quantity total_amount shipping_and_handling "
    "total_item_value dimensions_cm origin_phone_code destination_phone_code "
    "origin_country destination_country export_country"
).split()
ORDER_NUMBER_FIELDS = (
    "weight package_count total_quantity total_amount "
    "shipping_and_handling total_item_value"
).split()
ITEM_FIELDS = (
    "sku_code manufacturing_country_hts_code destination_country_hts_code hs_code "
    "product_description simplified_description country_of_manufacture"
).split()
NUMBER_FIELDS = (
    "gross_value number_of_units_for_this_sku unit_value_for_this_sku extended_value_for_this_sku"
).split()


def object_schema(properties):
    return {"type": "object", "properties": properties,
            "required": [key for key, schema in properties.items() if "null" not in schema["type"]],
            "additionalProperties": False}


STRING = {"type": ["string", "null"]}
NUMBER = {"type": ["number", "null"]}
INTEGER = {"type": ["integer", "null"]}
COMPANY_DESCRIPTIONS = {
    "company_name": "Invoice issuer/seller name. First priority: the name printed with the issuer's postal address in the same block, ahead of a separate logo/brand. Never substitute buyer, receiver, carrier, or bank names. Null if unknown.",
    "company_address": "Postal address paired with the selected invoice issuer/seller company_name, from that same company's block. Never use another party's address. Null if absent.",
}
RECEIVER_NAME_DESCRIPTIONS = {
    field: description + " Null when both destination_country and receiver_country are unavailable; never infer a country from a name or phone number."
    for field, description in {
        "receiver_company": "Receiver organization/company only. Null for a personal recipient without an organization; never use the customer's first and last name.",
        "receiver_firstname": "Receiver contact's given name from personal-name evidence; never split an organization name to populate it.",
        "receiver_lastname": "Receiver contact's family name from personal-name evidence; never split an organization name to populate it.",
    }.items()
}
COUNTRY_DESCRIPTIONS = {
    "origin_country": "Explicit invoice-wide goods origin/manufacture declaration only. Null if absent, ambiguous or conflicting, including when only item origins are present. Never infer from item countries, export or shipper address.",
    "export_country": "Explicit export/dispatch declaration or identified shipment departure/Ship From country. Null without departure evidence; a seller/shipper postal address alone is insufficient. Never substitute goods origin.",
    "shipper_country": "Country evidenced by the sender/shipper/from address, or null if absent. Retain it even when different from goods origin or export. Never copy origin or export into it, or change origin to match it.",
    "destination_country": "Actual goods delivery/Ship To country, separate from product origin and export country.",
    "receiver_country": "Country in the receiver's address.",
    "country_of_manufacture": (
        "Product country of origin/manufacture from explicit Country of Origin, COO, Made in, or Manufactured in evidence. "
        "Item-specific evidence takes precedence over an unambiguous declaration explicitly covering that item or all goods. "
        "Keep item-only origins on their items; never substitute the export/shipper country; "
        "null when product-origin evidence is absent."
    ),
}
INVOICE_SCHEMA = object_schema({
    "invoices": {"type": "array", "minItems": 1, "items": object_schema({
        "order_level": object_schema({
            k: INTEGER if k == "package_count" else NUMBER if k in ORDER_NUMBER_FIELDS else STRING
            for k in ORDER_FIELDS
        }),
        "item_level": {"type": "array", "minItems": 1, "items": object_schema({
            **{k: STRING for k in ITEM_FIELDS}, **{k: NUMBER for k in NUMBER_FIELDS},
        })},
        "shipment": object_schema({k: STRING for k in ("invoice_number", "invoice_date", "currency")}),
    })},
})

# Optional extensions preserve arbitrary printed labels without weakening types
# or allowing model-created keys to collide with downstream classification fields.
ADDITIONAL_FIELDS_SCHEMA = {
    "type": "array",
    "description": "Source fields without a matching standard property at this scope. Preserve repeated occurrences and printed values including units.",
    "items": {
        "type": "object",
        "properties": {
            "label": {"type": "string", "minLength": 1},
            "value": {"type": "string", "minLength": 1},
            "source_text": {"type": ["string", "null"], "minLength": 1,
                            "description": "Verbatim source excerpt, or null if unavailable."},
            "page_number": {"type": ["integer", "null"], "minimum": 1},
        },
        "required": ["label", "value", "source_text", "page_number"],
        "additionalProperties": False,
    },
}
_properties = INVOICE_SCHEMA["properties"]["invoices"]["items"]["properties"]
for _scope in (_properties["order_level"], _properties["shipment"],
               _properties["item_level"]["items"]):
    _scope["properties"]["additional_fields"] = ADDITIONAL_FIELDS_SCHEMA

# Pipeline-generated diagnostics, optional for existing extraction callers. These
# preserve unassociated source evidence without pretending it is an item invoice.
INVOICE_SCHEMA["properties"]["metadata_only_fragments"] = {
    "type": "array", "items": object_schema({
        "order_level": _properties["order_level"],
        "shipment": _properties["shipment"],
        "source_chunks": {"type": "array", "minItems": 1,
                          "items": {"type": "integer", "minimum": 1}},
        "source_pages": {"type": "array", "minItems": 1,
                         "items": {"type": "integer", "minimum": 1}},
        "reason": {"type": "string", "minLength": 1},
    }),
}
INVOICE_SCHEMA["properties"]["extraction_warnings"] = {
    "type": "array", "items": {"type": "string", "minLength": 1},
}

# Describe existing fields without changing the API's required keys or types.
_invoice_properties = INVOICE_SCHEMA["properties"]["invoices"]["items"]["properties"]
_invoice_properties["order_level"]["properties"]["weight"] = {
    **NUMBER, "description": "Invoice-wide weight. Prefer Weight, then Gross Weight, then Net Weight. Null if absent.",
}
for _group in (_invoice_properties["order_level"]["properties"],
               _invoice_properties["item_level"]["items"]["properties"]):
    for _field, _description in {**COMPANY_DESCRIPTIONS, **COUNTRY_DESCRIPTIONS,
                                 **RECEIVER_NAME_DESCRIPTIONS}.items():
        if _field in _group:
            _group[_field] = {**_group[_field], "description": _description}


MODEL_INVOICE_SCHEMA = deepcopy(INVOICE_SCHEMA)
MODEL_INVOICE_SCHEMA["properties"]["invoices"]["items"]["properties"]["has_origin_evidence"] = {
    "type": ["boolean", "null"],
    "description": (
        "True if any goods-origin or manufacturing declaration is present at invoice or item level, "
        "including blank, ambiguous or conflicting declarations. False if no such declaration appears "
        "in the supplied source. Null if the presence of a declaration cannot be established."
    ),
}


def normalize_order_weight(order):
    """Use one invoice weight and preserve any different legacy measurement."""
    result = dict(order)
    if not any(key in result for key in ("gross_weight", "net_weight")):
        return result
    result.setdefault("weight", None)
    for key in ("gross_weight", "net_weight"):
        value = result.pop(key, None)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Invalid invoice JSON at order_level.{key}: expected a number or null")
        if result["weight"] is None:
            result["weight"] = value
        elif value != result["weight"]:
            extras = result.get("additional_fields", [])
            entry = {"label": key.replace("_", " ").capitalize(), "value": str(value),
                     "source_text": None, "page_number": None}
            if isinstance(extras, list) and entry not in extras:
                result["additional_fields"] = [*extras, entry]
    return result


def _fill_missing_fields(value, schema):
    """Materialize absent nullable fields without coercing supplied values."""
    if schema.get("type") == "object" and isinstance(value, dict):
        result = normalize_order_weight(value) if "weight" in schema["properties"] else dict(value)
        for key, field_schema in schema["properties"].items():
            if key not in result:
                if "null" in field_schema["type"]:
                    result[key] = None
                elif field_schema["type"] == "object":
                    result[key] = {}
            if key in result:
                result[key] = _fill_missing_fields(result[key], field_schema)
        return result
    if schema.get("type") == "array" and isinstance(value, list):
        return [_fill_missing_fields(item, schema["items"]) for item in value]
    return value


def validate_invoice_schema(value, schema):
    """Validate any extraction contract with a compact, path-specific error."""
    from jsonschema import Draft202012Validator

    value = _fill_missing_fields(value, schema)
    errors = sorted(Draft202012Validator(schema).iter_errors(value),
                    key=lambda e: str(list(e.absolute_path)))
    if errors:
        error = errors[0]
        location = ".".join(map(str, error.absolute_path)) or "root"
        raise ValueError(f"Invalid invoice JSON at {location}: {error.message}")
    return value


def validate_invoice(value):
    return validate_invoice_schema(value, INVOICE_SCHEMA)
