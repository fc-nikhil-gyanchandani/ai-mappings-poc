# Project Status Report: "Extract & Transform" ETL Pipeline (v4)

## 1. Project Overview

**Stated Goal:** To build a scalable, country-centric, AI-driven ETL pipeline for preprocessing, mapping, extracting, and transforming trade data.

**Core Functionality:** The system is an end-to-end ETL pipeline with four main stages:
1.  **Preprocessing:** Cleans and standardizes raw source files (HTML, wide-format CSVs) into a consistent CSV format.
2.  **AI-Powered Mapping:** Uses a language model to automatically analyze preprocessed files and map their columns to a set of predefined canonical schemas.
3.  **Extraction:** Reads the preprocessed data using the AI-generated mappings and extracts it into a raw, structured "canonical" format.
4.  **Transformation:** Applies business logic to the canonical data to produce cleaned, normalized "staging" tables ready for downstream use.

The entire pipeline can be orchestrated via the command line or through an interactive Streamlit web application.

---

## 2. Repository File & Directory Structure

```
project_root/
├── adapter_v2/
│   ├── __pycache__/
│   ├── batch_mapping.py
│   ├── Datamapping.py
│   ├── main.ipynb
│   ├── mapper.py
│   ├── multi_schema_mapper.py
│   ├── newzealand_process.ipynb
│   ├── prompt.py
│   └── requirements.txt
├── config/
│   ├── main_config.yaml
│   ├── mappings/
│   │   ├── AU/
│   │   │   └── mappings.json
│   │   ├── CA/
│   │   │   └── mappings.json
│   │   ├── EU/
│   │   │   └── mappings.json
│   │   ├── UK/
│   │   │   └── mappings.json
│   │   ├── US/
│   │   │   └── mappings.json
│   │   └── update_mappings.py
│   └── transformations/
│       └── transformations.yaml
├── data/
│   ├── input/
│   │   └── (Country subdirectories with raw source files: .csv, .html, etc.)
│   ├── preprocessed/
│   │   └── (Country subdirectories with cleaned .csv files)
│   └── output/
│       └── (Country subdirectories)
│           ├── canonical/
│           │   └── (*.parquet files for raw, extracted data)
│           └── staging/
│               └── (*.parquet files for transformed, cleaned data)
├── schemas/
│   ├── canonical_country_origin_groups.yaml
│   ├── canonical_duty_rates.yaml
│   ├── staging_country_origin_groups.yaml
│   ├── staging_duty_rates.yaml
│   └── staging_hs_codes.yaml
├── src/
│   ├── __init__.py
│   ├── __pycache__/
│   ├── extractor.py
│   ├── main.py
│   ├── preprocessor.py
│   └── transformer.py
├── REPOSITORY_STATUS.md
├── requirements.txt
└── streamlit_app.py
```

---

## 3. Exhaustive File Content Analysis

### 3.1 Python Source Files

---

#### File: `src/main.py`

**Purpose:** Main orchestrator script that runs the full Preprocess -> Map -> Extract -> Transform ETL pipeline for specified countries.

**Content Breakdown:**
- **Imports:** Now includes `json`, `src.preprocessor.TariffPreprocessor`, `src.transformer.Transformer`, and `adapter_v2.multi_schema_mapper.MultiSchemaMapper`.
- **`load_config()`:** New function to load both YAML and JSON files, accommodating the new `mappings.json` format.
- **`enforce_schema()`:** Updated to handle a new schema structure where column names are under a `name` key.
- **`run_preprocessing()`:** New function to execute the preprocessing stage using `TariffPreprocessor`.
- **`run_adapter_and_generate_mappings()`:** New function that orchestrates the AI mapping generation using `MultiSchemaMapper`. It takes preprocessed files, runs them against all canonical schemas, determines the best fit, and saves the resulting `mappings.json` file.
- **`run_pipeline()`:** Completely rewritten to manage the new multi-stage pipeline.
    1.  Loads configuration and defines paths for `input`, `preprocessed`, `output/canonical`, and `output/staging` directories.
    2.  **Stage 0:** Calls `run_preprocessing()` and `run_adapter_and_generate_mappings()` to prepare data and mappings.
    3.  Loads the newly generated `mappings.json`.
    4.  Iterates through each file and canonical table defined in the mapping.
    5.  **Stage 1 (Extract):** Instantiates the `Extractor` with a **preprocessed file path** and extracts data into a "canonical" DataFrame. Saves the result to the `output/{country}/canonical/` directory.
    6.  **Stage 2 (Transform):** Instantiates the `Transformer` and applies transformations to the canonical DataFrame, creating one or more "staging" DataFrames. It saves these to the `output/{country}/staging/` directory.
- **Main Execution Block:** Remains similar, allowing the pipeline to be run for a single country or all available countries from the command line.

---

#### File: `src/extractor.py`

**Purpose:** Core extraction class. It now focuses on extracting data from **preprocessed** files using AI-generated mappings.

**Content Breakdown:**
- **`__init__()`:** No major changes.
- **`extract()`:**
    - Now supports `'json'` as a `source_type`.
    - Can infer `source_type` from the file extension if not provided in the mapping config.
- **`_extract_from_csv()`:** Rewritten to handle many-to-one mappings. If multiple source columns map to the same destination column, their values are concatenated.
- **`_extract_from_json()`:** New method to support JSONL files, also featuring the same many-to-one concatenation logic as the CSV method.
- **`_extract_from_html()`:** Largely unchanged, but now used less directly as the preprocessor handles HTML to CSV conversion first.
- **Standalone Execution:** Includes a `__main__` block to run the extraction stage independently for debugging.

---

#### File: `src/preprocessor.py`

**Purpose:** New module responsible for the initial data cleaning and standardization stage.

**Content Breakdown:**
- **Class `TariffPreprocessor`:**
    - **`process_html_tables()`:** Extracts all `<table>` elements from an HTML file, intelligently handles specific document layouts (like EU trade agreements), and saves the combined data as a single, clean CSV file. It can also detect and pivot wide-format tables (where tariff treatments are columns).
    - **`pivot_tariff_treatments()`:** Pivots CSV files where tariff treatments are columns (e.g., `TPHS.csv`) into a long format with `tariff_treatment` and `rate` columns.
    - **`detect_and_process_file()`:** Automatically determines if a file is HTML (needs table extraction) or a CSV that needs pivoting.
    - **`process_country_directory()`:** Iterates through all files in a country's input directory and applies the necessary preprocessing steps, saving results to the `data/preprocessed/{country}/` directory.

---

#### File: `src/transformer.py`

**Purpose:** New module responsible for the final transformation stage, converting raw canonical data into clean staging tables.

**Content Breakdown:**
- **Class `Transformer`:**
    - **`__init__()`:** Loads transformation configurations from `config/transformations/transformations.yaml`.
    - **`transform_duty_rates()`:** Converts a `canonical_duty_rates` DataFrame into a `staging_duty_rates` DataFrame. This involves parsing raw duty text (e.g., "5% or $1.2/kg") into structured columns (`ad_valorem_percent`, `specific_min`, `currency_code`), normalizing HS codes, and standardizing treatment codes.
    - **`transform_hs_codes()`:** Creates a distinct list of HS codes and their descriptions from a duty rates DataFrame.
    - **`transform_country_origin_groups()`:** Cleans country-group relationship data by mapping country names to standard ISO codes.
    - **Helper Methods:** Contains numerous private methods for parsing, normalization, and code extraction (`_parse_duty_rate`, `_normalize_hs_code`, etc.).

---

#### File: `adapter_v2/multi_schema_mapper.py`

**Purpose:** Core component of the AI-powered mapping stage.

**Content Breakdown:**
- **Class `MultiSchemaMapper`:**
    - Wraps the `BatchMappingPipeline` to orchestrate a many-to-many mapping process.
    - **`process_files_with_multiple_schemas()`:** Takes a directory of preprocessed data files and a directory of schema files. It then iterates through every possible combination, sending each file and schema to the AI model to generate a column mapping.
    - **`get_best_schema_per_file()`:** After all combinations are processed, this method analyzes the results for each file to determine which schema produced the highest mapping rate (i.e., the most successfully mapped columns).
    - The results are used by `src/main.py` to construct the final `mappings.json` file for the extraction stage.

---

#### File: `streamlit_app.py`

**Purpose:** Provides a user-friendly web interface for running and visualizing the entire ETL pipeline.

**Content Breakdown:**
- A multi-tab Streamlit application:
    - **Tab 1: Preprocessing:** Allows users to select a country and a raw file, view its content, run the preprocessor, and see the resulting cleaned CSV.
    - **Tab 2: AI Mapping:** Lets the user select a country and trigger the `MultiSchemaMapper` to generate mappings, displaying the results and the AI's best schema choice for each file.
    - **Tab 3: Extraction:** Uses the generated mappings to run the `Extractor` and displays the resulting raw canonical DataFrame.
    - **Tab 4: Transformation:** Takes the canonical data from the extraction step and runs the `Transformer`, displaying the final, cleaned staging DataFrames.

---

### 3.2 Configuration Files

---

#### File: `config/main_config.yaml`

**Purpose:** Main configuration file defining base paths and available countries.

**Content Breakdown:**
- **`paths`:** Now includes `preprocessed_data_dir: 'data/preprocessed/'` to specify the location for cleaned source files.
- **`available_countries`:** Unchanged, lists all countries the pipeline can process.

---

#### File: `config/mappings/*.json` (Example: `CA/mappings.json`)

**Purpose:** Country-specific, AI-generated mapping configurations. The format has changed from YAML to JSON and the structure is completely new.

**Content Breakdown:**
- The root keys are now the **preprocessed filenames** (e.g., `"TPHS_pivoted.csv"`).
- Each filename key contains an object where the key is the **canonical table** it maps to (e.g., `"canonical_duty_rates"`).
- The mapping configuration itself is nested inside, containing the `mapping` dictionary (source column -> canonical column), `static_columns`, and metadata from the AI generation process like `description` and `mapping_stats`.
- This structure allows a single country's mapping file to handle multiple source files, each mapping to a different canonical table.

---

### 3.3 Schema Files

The repository now includes schemas for the new **staging** tables, which define the structure of the final, cleaned output.

- `schemas/staging_duty_rates.yaml`
- `schemas/staging_hs_codes.yaml`
- `schemas/staging_country_origin_groups.yaml`

---

## 4. Summary of Current Architecture

The repository implements a sophisticated, multi-stage "Extract & Transform" ETL pipeline with the following characteristics:

**Processing Model:**
1.  **Preprocess:** Raw input files are cleaned and standardized into a consistent tabular format (CSV).
2.  **AI Map:** Preprocessed files are analyzed by an AI model against all available schemas to automatically generate optimal column mappings.
3.  **Extract:** The extractor uses the AI-generated mappings to load preprocessed data into raw, schema-aligned "canonical" tables.
4.  **Transform:** The transformer applies business logic, parsing, and normalization to the canonical data to produce clean "staging" tables.
5.  **Output:** All intermediate and final data products are saved in Parquet format in a structured `data/output/{country}/{canonical|staging}` directory.

**Key Technologies:**
- **Python:** Core programming language.
- **Pandas:** For all data manipulation.
- **AI (OpenAI Models):** For automatic schema mapping.
- **Streamlit:** For the interactive web UI.
- **PyYAML/JSON:** For configuration.
- **Parquet:** For efficient data storage.

**Supported Countries:**
- Canada (CA), Australia (AU), European Union (EU), United Kingdom (UK), United States (US).

---

*End of Repository Status Report*
