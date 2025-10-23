import streamlit as st
import os
import pandas as pd
import streamlit.components.v1 as components
from pathlib import Path
import sys
import yaml

# Add project root to Python path
project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.preprocessor import TariffPreprocessor
from adapter_v2.multi_schema_mapper import MultiSchemaMapper
from src.extractor import Extractor
from src.transformer import Transformer

# --- Helper Functions ---
def load_yaml(path: Path) -> dict:
    """Load a YAML configuration file."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        st.error(f"YAML file not found at: {path}")
        return {}
    except Exception as e:
        st.error(f"Error loading YAML file at {path}: {e}")
        return {}

def enforce_schema(df: pd.DataFrame, schema_path: Path) -> pd.DataFrame:
    """Ensures a DataFrame conforms to the specified canonical schema."""
    if not schema_path.exists():
        st.warning(f"Schema file not found at {schema_path}. Skipping schema enforcement.")
        return df
        
    schema_config = load_yaml(schema_path)
    schema_columns = [col['name'] for col in schema_config.get('columns', [])]
    
    if not schema_columns:
        st.warning(f"No columns defined in schema {schema_path}. Skipping schema enforcement.")
        return df

    # Add missing columns with None
    for col in schema_columns:
        if col not in df.columns:
            df[col] = None

    # Reorder and select only schema columns
    return df[schema_columns]

st.set_page_config(layout="wide", page_title="Data Processing Pipeline")

st.title("Data Processing and Mapping Pipeline")

tab1, tab2, tab3, tab4 = st.tabs(["1. Preprocessing", "2. AI Mapping", "3. Extraction", "4. Transformation"])

with tab1:
    st.header("Step 1: Preprocess Raw Files")
    st.write("Select a country and a file to view its raw content. After running the preprocessor for the selected country, the cleaned CSV output will be displayed here.")

    # --- Country Selection ---
    input_data_dir = project_root / "data" / "input"
    available_countries = [d.name for d in input_data_dir.iterdir() if d.is_dir()]
    selected_country = st.selectbox("Select a country:", available_countries)

    if selected_country:
        country_input_dir = input_data_dir / selected_country
        preprocessed_output_dir = project_root / "data" / "preprocessed"
        country_preprocessed_dir = preprocessed_output_dir / selected_country

        # --- File Selection ---
        try:
            input_files = [f.name for f in country_input_dir.iterdir() if f.is_file()]
            if not input_files:
                st.warning(f"No input files found in `{country_input_dir}`.")
                st.stop()
            selected_file = st.selectbox("Select a file to view:", input_files)
        except FileNotFoundError:
            st.error(f"Input directory not found: {country_input_dir}")
            st.stop()

        # --- Display Columns ---
        col1, col2 = st.columns(2)
        
        if selected_file:
            input_file_path = country_input_dir / selected_file
            output_file_name = Path(selected_file).stem + ".csv"
            output_file_path = country_preprocessed_dir / output_file_name

            # --- Left Column: Raw Input ---
            with col1:
                st.subheader("Raw Input File")
                st.write(f"`{selected_file}`")
                try:
                    if input_file_path.suffix.lower() in ['.html', '.htm']:
                        with open(input_file_path, 'r', encoding='utf-8') as f:
                            html_content = f.read()
                        components.html(html_content, height=600, scrolling=True)
                    elif input_file_path.suffix.lower() == '.csv':
                        df_input = pd.read_csv(input_file_path)
                        st.dataframe(df_input)
                    else:
                        st.info(f"Cannot display preview for {input_file_path.suffix} files.")
                except Exception as e:
                    st.error(f"Error reading or displaying file: {e}")

            # --- Right Column: Preprocessed Output ---
            with col2:
                st.subheader("Preprocessed Output")
                if output_file_path.exists():
                    st.write(f"`{output_file_name}`")
                    try:
                        df_output = pd.read_csv(output_file_path)
                        st.dataframe(df_output)
                    except Exception as e:
                        st.error(f"Error reading preprocessed file: {e}")
                else:
                    st.info("Preprocessed file will be shown here after running the preprocessor.")

    # --- Run Preprocessor Button ---
    if st.button("Run Preprocessor for Selected Country"):
        if selected_country:
            with st.spinner(f"Preprocessing all files for {selected_country}..."):
                preprocessor = TariffPreprocessor(str(input_data_dir), str(preprocessed_output_dir))
                results = preprocessor.process_country_directory(selected_country)
                
                st.success("Preprocessing complete!")
                
                if results.get('output_files'):
                    st.write("Generated preprocessed files:")
                    for f in results['output_files']:
                        st.code(Path(f).name, language=None)
                else:
                    st.write("No new files were generated. They may already be up-to-date.")

                if results.get('errors'):
                    st.warning("Encountered some errors:")
                    st.json(results['errors'])
                
                # Refresh the app to show the new output file
                st.rerun()
        else:
            st.warning("Please select a country first.")

with tab2:
    st.header("Step 2: Generate Mappings with AI")
    st.write("This tab uses the preprocessed CSV files and your defined schemas to generate column mappings using an AI model.")

    # Directory selection for preprocessed files
    preprocessed_data_dir = project_root / "data" / "preprocessed"
    available_countries_preprocessed = [d.name for d in preprocessed_data_dir.iterdir() if d.is_dir() and any(d.iterdir())]
    
    selected_country_mapping = st.selectbox("Select a country to generate mappings for:", available_countries_preprocessed)

    if selected_country_mapping:
        st.write(f"You selected: `{selected_country_mapping}`")
        country_preprocessed_dir = preprocessed_data_dir / selected_country_mapping
        schemas_dir = project_root / "schemas"
        
        if st.button("Generate Mappings"):
            with st.spinner(f"Generating mappings for {selected_country_mapping}... This may take a moment."):
                mapper = MultiSchemaMapper(model="gpt-4o-mini", temperature=0.1)
                
                # We are not saving the output to a file here, just displaying it
                results = mapper.process_files_with_multiple_schemas(
                    data_dir=str(country_preprocessed_dir),
                    schema_dir=str(schemas_dir),
                    output_file=os.devnull  # Don't write to a file
                )

                st.success("Mapping generation complete!")

                if not results:
                    st.error("The adapter did not return any results.")
                else:
                    st.write("### Generated Mappings")
                    
                    best_schemas = mapper.get_best_schema_per_file()

                    for file_name, best_schema_info in best_schemas.items():
                        with st.expander(f"**File:** `{file_name}` -> **Best Schema:** `{best_schema_info.get('best_schema')}`"):
                            
                            schema_name = best_schema_info.get('best_schema')
                            if schema_name:
                                mapping_details = results.get(file_name, {}).get(schema_name, {})
                                st.json(mapping_details.get("mapping", {}))
                            else:
                                st.warning("Could not determine the best schema for this file.")


with tab3:
    st.header("Step 3: Extract Data with Mappings")
    st.write("This final step uses the AI-generated mappings to extract data from the preprocessed files and display the structured output.")

    # Directory selection
    preprocessed_data_dir_ext = project_root / "data" / "preprocessed"
    available_countries_ext = [d.name for d in preprocessed_data_dir_ext.iterdir() if d.is_dir() and any(d.iterdir())]
    
    selected_country_ext = st.selectbox("Select a country to extract data for:", available_countries_ext)

    if selected_country_ext:
        country_preprocessed_dir_ext = preprocessed_data_dir_ext / selected_country_ext
        mappings_dir = project_root / "config" / "mappings"
        country_mapping_path = mappings_dir / selected_country_ext / "mappings.json"

        # Automatically generate mappings if they don't exist
        if not country_mapping_path.exists():
            st.info(f"Mappings file not found for {selected_country_ext}. Generating them now...")
            with st.spinner("Generating mappings..."):
                mapper = MultiSchemaMapper(model="gpt-4o-mini", temperature=0.1)
                schemas_dir = project_root / "schemas"
                
                results = mapper.process_files_with_multiple_schemas(
                    data_dir=str(country_preprocessed_dir_ext),
                    schema_dir=str(schemas_dir),
                    output_file=os.devnull
                )

                if results:
                    best_schemas = mapper.get_best_schema_per_file()
                    final_mappings = {}
                    for file_name, best_schema_info in best_schemas.items():
                        schema_name = best_schema_info.get("best_schema")
                        if schema_name:
                            canonical_table = Path(schema_name).stem
                            mapping_details = results.get(file_name, {}).get(schema_name, {})
                            final_mappings[file_name] = {
                                canonical_table: {"columns": mapping_details.get("mapping", {})}
                            }
                    
                    country_mapping_path.parent.mkdir(exist_ok=True, parents=True)
                    with open(country_mapping_path, 'w') as f:
                        import json
                        json.dump(final_mappings, f, indent=4)
                    
                    st.success(f"Mappings generated and saved to `{country_mapping_path}`")
                else:
                    st.error("Could not automatically generate mappings.")
                    st.stop()

        if st.button("Run Extractor"):
            with st.spinner(f"Extracting data for {selected_country_ext}..."):
                try:
                    with open(country_mapping_path, 'r') as f:
                        import json
                        mappings = json.load(f)

                    st.write("### Extracted Data")
                    
                    for source_file, canonical_tables in mappings.items():
                        input_file_path = country_preprocessed_dir_ext / source_file
                        
                        if not input_file_path.exists():
                            st.warning(f"File `{source_file}` not found in preprocessed directory. Skipping.")
                            continue

                        with st.expander(f"**File:** `{source_file}`"):
                            for canonical_table, mapping_config in canonical_tables.items():
                                st.write(f"**Canonical Table:** `{canonical_table}`")
                                
                                extractor = Extractor(str(input_file_path), mapping_config)
                                extracted_df = extractor.extract()
                                
                                st.dataframe(extracted_df)

                except Exception as e:
                    st.error(f"An error occurred during extraction: {e}")

with tab4:
    st.header("Step 4: Transform Data")
    st.write("This final step takes the extracted, canonical data and applies business logic to transform it into the final staging format.")

    # Directory selection
    preprocessed_data_dir_trans = project_root / "data" / "preprocessed"
    available_countries_trans = [d.name for d in preprocessed_data_dir_trans.iterdir() if d.is_dir() and any(d.iterdir())]
    
    selected_country_trans = st.selectbox("Select a country to transform:", available_countries_trans)

    if selected_country_trans:
        # Define paths
        country_preprocessed_dir_trans = preprocessed_data_dir_trans / selected_country_trans
        mappings_dir_trans = project_root / "config" / "mappings"
        country_mapping_path_trans = mappings_dir_trans / selected_country_trans / "mappings.json"
        schemas_dir_trans = project_root / "schemas"

        if st.button("Run Extractor and Transformer"):
            if not country_mapping_path_trans.exists():
                st.error(f"Mappings file not found for {selected_country_trans}. Please generate it in Tab 2 or 3 first.")
                st.stop()

            with st.spinner(f"Running full ETL pipeline for {selected_country_trans}..."):
                try:
                    # Load mappings
                    with open(country_mapping_path_trans, 'r') as f:
                        import json
                        mappings = json.load(f)

                    st.write("### Transformed Staging Data")
                    transformer = Transformer()
                    
                    # Process each file in the mapping
                    for source_file, canonical_tables in mappings.items():
                        input_file_path = country_preprocessed_dir_trans / source_file
                        
                        if not input_file_path.exists():
                            st.warning(f"File `{source_file}` not found. Skipping.")
                            continue

                        with st.expander(f"**Source File:** `{source_file}`"):
                            for canonical_table, mapping_config in canonical_tables.items():
                                # STAGE 1: EXTRACT
                                st.write(f"**Canonical Table:** `{canonical_table}`")
                                extractor = Extractor(str(input_file_path), mapping_config)
                                canonical_df = extractor.extract()

                                # Enforce schema
                                schema_path = schemas_dir_trans / f"{canonical_table}.yaml"
                                canonical_df = enforce_schema(canonical_df, schema_path)

                                # STAGE 2: TRANSFORM
                                canonical_table_transformations = transformer.transformation_configs.get(canonical_table)
                                if not canonical_table_transformations:
                                    st.warning(f"No transformations found for `{canonical_table}`.")
                                    continue

                                for staging_table, _ in canonical_table_transformations.items():
                                    st.write(f"**Staging Table:** `{staging_table}`")
                                    staging_df = None
                                    if staging_table == 'staging_duty_rates':
                                        staging_df = transformer.transform_duty_rates(canonical_df, country_code=selected_country_trans)
                                    elif staging_table == 'staging_hs_codes':
                                        staging_df = transformer.transform_hs_codes(canonical_df)
                                    elif staging_table == 'staging_country_origin_groups':
                                        staging_df = transformer.transform_country_origin_groups(canonical_df)
                                    
                                    if staging_df is not None and not staging_df.empty:
                                        st.dataframe(staging_df)
                                    else:
                                        st.info("Transformation resulted in an empty table.")

                except Exception as e:
                    st.error(f"An error occurred during the process: {e}")
