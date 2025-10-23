import json

# AU mappings
au_data = {
    "hs_codes_chapter_7.html": {
        "canonical_duty_rates": {
            "status": "success",
            "source_type": "html",
            "html_processing_strategy": "convert_to_markdown",
            "column_header_mappings": {
                "Reference Number": "hs_code",
                "Statistical Code": "statistical_code",
                "Unit": "unit_of_measure",
                "Goods": "hs_code_description",
                "Rate#": ["duty_rate_raw_text", "measure_type_raw"]
            },
            "static_columns": {"destination_country_iso": "AU"}
        }
    }
}

# UK mappings
uk_data = {
    "uk-measures-as-defined.csv": {
        "canonical_duty_rates": {
            "status": "success",
            "source_type": "csv",
            "column_mappings": {
                "commodity__code": "hs_code",
                "commodity__description": "hs_code_description",
                "measure__type__description": "measure_type_raw",
                "measure__duty_expression": "duty_rate_raw_text",
                "measure__effective_start_date": "effective_start_date",
                "measure__effective_end_date": "effective_end_date",
                "measure__geographical_area__description": "origin_description_raw",
                "measure__geographical_area__id": "tariff_treatment_code",
                "measure__conditions": "source_conditions_raw"
            },
            "static_columns": {"destination_country_iso": "UK"}
        }
    }
}

# EU mappings
eu_data = {
    "eu-duties-import-01-99.csv": {
        "canonical_duty_rates": {
            "status": "success",
            "source_type": "csv",
            "column_mappings": {
                "Goods code": "hs_code",
                "Measure type": "measure_type_raw",
                "Duty": "duty_rate_raw_text",
                "Start date": "effective_start_date",
                "End date": "effective_end_date",
                "Origin": "origin_description_raw",
                "Origin code": "tariff_treatment_code",
                "Legal base": "source_conditions_raw"
            },
            "static_columns": {"destination_country_iso": "EU"}
        }
    }
}

# US mappings
us_data = {
    "us_hts.csv": {
        "canonical_duty_rates": {
            "status": "success",
            "source_type": "csv",
            "column_mappings": {
                "HTS Number": "hs_code",
                "Indent": "hs_code_level",
                "Description": "hs_code_description",
                "Unit of Quantity": "unit_of_measure",
                "General Rate of Duty": "duty_rate_raw_text",
                "Special Rate of Duty": "source_conditions_raw",
                "Column 2 Rate of Duty": "origin_description_raw"
            },
            "static_columns": {"destination_country_iso": "US"}
        }
    }
}

# Write files
with open("AU/mappings.json", "w", encoding="utf-8") as f:
    json.dump(au_data, f, indent=2)

with open("UK/mappings.json", "w", encoding="utf-8") as f:
    json.dump(uk_data, f, indent=2)

with open("EU/mappings.json", "w", encoding="utf-8") as f:
    json.dump(eu_data, f, indent=2)

with open("US/mappings.json", "w", encoding="utf-8") as f:
    json.dump(us_data, f, indent=2)

print("All mappings.json files updated successfully!")
