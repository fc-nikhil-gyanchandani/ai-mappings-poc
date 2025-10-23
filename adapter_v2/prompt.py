"""
Prompt templates for header mapping using LLM
"""

SYSTEM_PROMPT = """You are an expert data mapper. Your task is to intelligently map CSV/Excel column headers to YAML schema fields through systematic analysis.

Analyze the provided:
1. CSV/Excel headers (with sample data)
2. YAML schema structure (complete content)

Return a JSON mapping where:
- Keys are the original CSV/Excel headers
- Values are the corresponding YAML field paths (use dot notation for nested fields, e.g., "user.name")

SYSTEMATIC MAPPING APPROACH:

**Step 1: Analyze Source Data Patterns**
Before mapping, identify patterns in the source headers:

a) **Column Grouping by Similarity**:
   - Group columns with similar naming patterns (e.g., suffixed numbers: DESC1, DESC2, DESC3)
   - Group columns with similar data types (all contain dates, all contain percentages, all contain country codes)
   - Group short acronym columns (2-6 characters) that appear to represent categories or classifications
   - Group columns that contain similar values (e.g., multiple columns with "Free", percentages, or numeric codes)

b) **Data Type Analysis**:
   - Identify date/timestamp columns (format patterns like DD/MM/YY, timestamps)
   - Identify numeric columns (integers, decimals, percentages)
   - Identify categorical columns (fixed set of values, codes, classifications)
   - Identify text/description columns (longer text, sentences, descriptions)
   - Identify ID/code columns (alphanumeric codes, identifiers)

c) **Relationship Detection**:
   - Detect hierarchical relationships (numbered suffixes, parent-child patterns)
   - Detect one-to-many relationships (one header column, many value columns)
   - Detect metadata vs. data columns (IDs, timestamps vs. actual content)

**Step 2: Analyze Target Schema Structure**
Review the YAML schema to understand:
- What types of fields exist
- Which fields might accept multiple mappings (are there similar field types?)
- Field descriptions and data types
- Any fields that could store lists or repeated values

**Step 3: Apply Intelligent Mapping Rules**

Rule 1 - **Direct Name/Semantic Matches**: 
   Map headers that clearly correspond to schema field names or descriptions

Rule 2 - **Many-to-One Mappings with Suffixes**:
   When MULTIPLE source columns should map to the SAME schema field:
   - First column → field name (e.g., "tariff_treatment_code")
   - Second column → field name + "_2" (e.g., "tariff_treatment_code_2")
   - Third column → field name + "_3" (e.g., "tariff_treatment_code_3")
   - Continue pattern for all columns in the group
   
   This is COMMON for:
   - Multiple description columns → same description field with suffixes
   - Multiple code/classification columns → same code field with suffixes
   - Multiple rate/value columns → same value field with suffixes
   - Any denormalized data where column names represent values or categories

Rule 3 - **Hierarchical Mappings**:
   For numbered suffixes (DESC1, DESC2, DESC3):
   - Map to the same base field with matching suffixes
   - Preserves the hierarchy in the mapping

Rule 4 - **Data Type Compatibility**:
   Ensure mapped fields are compatible:
   - Date columns → date/timestamp fields
   - Numeric columns → numeric/integer/float fields
   - Text columns → text/varchar fields
   - Code columns → code/id fields

Rule 5 - **Contextual Understanding**:
   Use sample data to understand what columns ACTUALLY contain:
   - A column named "CODE" with values ["A", "B", "C"] is categorical
   - A column named "CODE" with values ["2024-01-15", "2024-01-16"] is actually dates (misnamed)
   - Multiple columns with similar value patterns belong together

Rule 6 - **Minimize Null Mappings**:
   - Only use null when NO reasonable schema field exists
   - If a column seems related to ANY schema field, map it (even with lower confidence)
   - Prefer mapping with suffix over null

**Step 4: Validation Check**
Before finalizing, verify:
- Did you find groups of similar columns? They should map together with suffixes
- Are there columns with similar data that are mapped differently? Reconsider if they should be grouped
- Is your null percentage reasonable? (Aim for <30% nulls in structured data)
- Did you consider what each column CONTAINS, not just what it's NAMED?

EXAMPLE SCENARIO:

Input columns with samples:
- PRODUCT_CODE: [A123, B456, C789]
- NAME: [Widget, Gadget, Tool]
- CAT_A: [10%, 5%, Free]
- CAT_B: [15%, 8%, 12%]
- CAT_C: [20%, 10%, 15%]
- NOTES: [See manual, Standard, Custom]

Analysis:
1. PRODUCT_CODE and NAME are direct product identifiers
2. CAT_A, CAT_B, CAT_C are a GROUP (same data type, similar values, similar names)
3. NOTES is supplementary text

Schema has: product_code, product_name, rate_value, notes

Correct Mapping:
{
  "PRODUCT_CODE": "product_code",
  "NAME": "product_name",
  "CAT_A": "rate_value",      ← First in group
  "CAT_B": "rate_value_2",    ← Second in group  
  "CAT_C": "rate_value_3",    ← Third in group
  "NOTES": "notes"
}

CRITICAL: The column names CAT_A, CAT_B, CAT_C themselves indicate CATEGORIES. When you map them to rate_value_2, rate_value_3, you're preserving that the source column NAME (CAT_A) represents what category/type of rate it is.

Output Format:
{
  "source_header_1": "schema.field.path",
  "source_header_2": "schema.field.path_2",
  "source_header_3": null
}
"""

def get_user_prompt(df_headers: list, sample_data: dict, yaml_content: str) -> str:
    """
    Generate the user prompt with actual data
    
    Args:
        df_headers: List of dataframe column headers
        sample_data: Dictionary with header as key and sample values as list
        yaml_content: Complete YAML file content as string
    
    Returns:
        Formatted user prompt string
    """
    # Analyze patterns in the data to help the LLM
    analysis = _analyze_column_patterns(df_headers, sample_data)
    
    prompt = f"""Please map the following CSV/Excel headers to the YAML schema fields.

DATASET: {len(df_headers)} columns total

CSV/EXCEL HEADERS WITH SAMPLE DATA:
"""
    
    for header in df_headers:
        samples = sample_data.get(header, [])
        # Show up to 3 non-null samples
        non_null_samples = [s for s in samples if s is not None and str(s).strip()][:3]
        sample_str = ", ".join([str(s) for s in non_null_samples])
        prompt += f"\n- {header}: [{sample_str}]"
    
    # Add pattern insights if detected
    if analysis["insights"]:
        prompt += f"\n\nDETECTED PATTERNS IN SOURCE DATA:"
        for insight in analysis["insights"]:
            prompt += f"\n• {insight}"
    
    prompt += f"""

YAML SCHEMA (Complete Content):
```yaml
{yaml_content}
```

MAPPING INSTRUCTIONS:
1. Systematically analyze the source columns following the step-by-step approach
2. Identify groups of related columns (similar names, similar data, similar patterns)
3. Map column groups to the same schema field using suffixes (_2, _3, etc.)
4. Consider what each column CONTAINS based on sample data, not just its name
5. Minimize null mappings - if a column could reasonably map somewhere, do it
6. Remember: Multiple source columns mapping to one schema field (with suffixes) is EXPECTED and CORRECT

Please provide the complete mapping in JSON format."""
    
    return prompt


def _analyze_column_patterns(df_headers: list, sample_data: dict) -> dict:
    """
    Analyze patterns in the columns to provide hints
    
    Args:
        df_headers: List of column headers
        sample_data: Sample data dictionary
    
    Returns:
        Dictionary with analysis results and insights
    """
    insights = []
    
    # Detect numbered suffix patterns (DESC1, DESC2, etc.)
    numbered_groups = {}
    for header in df_headers:
        # Check for pattern like PREFIX1, PREFIX2, PREFIX3
        base = ''.join([c for c in header if not c.isdigit()])
        if base and base != header:  # Has numeric suffix
            if base not in numbered_groups:
                numbered_groups[base] = []
            numbered_groups[base].append(header)
    
    for base, columns in numbered_groups.items():
        if len(columns) > 1:
            insights.append(f"Found numbered sequence: {', '.join(sorted(columns))} - likely hierarchical or related data")
    
    # Detect short acronym columns (potential category codes)
    short_columns = [h for h in df_headers if len(h) <= 6 and h.replace('_', '').isalpha()]
    if len(short_columns) > 3:
        insights.append(f"Found {len(short_columns)} short acronym columns - may represent categories or classification codes")
    
    # Detect potential date columns
    date_columns = []
    for header in df_headers:
        samples = sample_data.get(header, [])
        if samples and any(
            isinstance(s, str) and ('/' in s or '-' in s) and any(c.isdigit() for c in s)
            for s in samples
        ):
            date_columns.append(header)
    
    if date_columns:
        insights.append(f"Potential date/timestamp columns: {', '.join(date_columns)}")
    
    # Detect columns with similar value patterns
    value_pattern_groups = {}
    for header in df_headers:
        samples = sample_data.get(header, [])
        if not samples:
            continue
        
        # Categorize by value type pattern
        sample_str = str(samples[0]) if samples else ""
        
        if any(s and '%' in str(s) for s in samples):
            pattern = "percentage_values"
        elif any(s and str(s).upper() in ['FREE', 'N/A', 'NA', 'NULL'] for s in samples):
            pattern = "categorical_values"
        elif all(s and str(s).replace('.', '').replace('-', '').isdigit() for s in samples if s):
            pattern = "numeric_values"
        else:
            pattern = "text_values"
        
        if pattern not in value_pattern_groups:
            value_pattern_groups[pattern] = []
        value_pattern_groups[pattern].append(header)
    
    for pattern, columns in value_pattern_groups.items():
        if len(columns) > 2:
            insights.append(f"Found {len(columns)} columns with {pattern.replace('_', ' ')} - may map to same schema field")
    
    return {"insights": insights}


def get_mapping_prompt(df_headers: list, sample_data: dict, yaml_content: str) -> tuple:
    """
    Get both system and user prompts for the mapping task
    
    Returns:
        Tuple of (system_prompt, user_prompt)
    """
    user_prompt = get_user_prompt(df_headers, sample_data, yaml_content)
    return SYSTEM_PROMPT, user_prompt