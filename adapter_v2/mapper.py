"""
Header mapping module using OpenAI LLM
"""

import json
import os
import re
from typing import Dict, List, Optional
from openai import OpenAI
from dotenv import load_dotenv
from .prompt import get_mapping_prompt


class HeaderMapper:
    """
    Maps dataframe headers to YAML schema fields using OpenAI LLM
    """
    
    def __init__(
        self, 
        model: str = "gpt-4o-mini", 
        temperature: float = 0.1
    ):
        """
        Initialize the HeaderMapper with OpenAI client
        
        Args:
            model: OpenAI model to use (default: gpt-4o-mini for cost efficiency)
                   Supported models:
                   - Chat Completions API: gpt-4o, gpt-4o-mini, o1-preview, o1-mini, o1
                   - Responses API: gpt-5
            temperature: Temperature for response generation (lower = more deterministic)
                        Note: o1 models (o1-preview, o1-mini, o1) don't support temperature
        """
        # Load environment variables from .env file
        load_dotenv()
        
        # Initialize OpenAI client
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables. Please check your .env file.")
        
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        
        # Check if model is an o1 model (doesn't support temperature)
        self.is_o1_model = any(model.startswith(prefix) for prefix in ['o1', 'o1-preview', 'o1-mini'])
        
        # Check if model uses Responses API (gpt-5)
        self.is_responses_api = model.startswith('gpt-5')
    
    def map_headers(
        self,
        df_headers: List[str],
        sample_data: Dict[str, List],
        yaml_content: str,
        max_retries: int = 3
    ) -> Dict[str, Optional[str]]:
        """
        Map dataframe headers to YAML schema fields using LLM
        
        Args:
            df_headers: List of column headers from the dataframe
            sample_data: Dictionary with headers as keys and sample values as lists
            yaml_content: Complete YAML file content as string
            max_retries: Maximum number of retry attempts for failed requests
        
        Returns:
            Dictionary mapping original headers to YAML field paths
        """
        # Get the prompts
        system_prompt, user_prompt = get_mapping_prompt(
            df_headers, sample_data, yaml_content
        )
        
        last_error = None
        
        # Retry loop
        for attempt in range(max_retries):
            try:
                # Use different API for gpt-5 (Responses API)
                if self.is_responses_api:
                    # GPT-5 uses Responses API
                    # Combine system and user prompts into a single string
                    combined_prompt = f"{system_prompt}\n\n{user_prompt}"
                    
                    response = self.client.responses.create(
                        model=self.model,
                        input=combined_prompt  # String input, not object
                    )
                    
                    # Extract response from Responses API
                    mapping_json = response.output_text
                    
                else:
                    # GPT-4 and o1 models use Chat Completions API
                    api_params = {
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ]
                    }
                    
                    # Add temperature and response_format only for non-o1 models
                    if not self.is_o1_model:
                        api_params["temperature"] = self.temperature
                        api_params["response_format"] = {"type": "json_object"}
                    
                    # Call OpenAI Chat Completions API
                    response = self.client.chat.completions.create(**api_params)
                    
                    # Validate response structure
                    if not response.choices:
                        raise Exception("OpenAI returned empty response (no choices)")
                    
                    if not response.choices[0].message.content:
                        raise Exception("OpenAI returned empty content")
                    
                    # Extract response from Chat Completions API
                    mapping_json = response.choices[0].message.content
                
                # Handle empty or whitespace-only responses
                if not mapping_json or not mapping_json.strip():
                    error_msg = f"Empty response from API (attempt {attempt + 1}/{max_retries})"
                    if attempt < max_retries - 1:
                        print(f"⚠️  {error_msg}. Retrying...")
                        last_error = error_msg
                        continue
                    else:
                        raise Exception(f"{error_msg}. This may indicate an issue with the model or prompt.")
                
                # Try to parse JSON
                try:
                    mapping = json.loads(mapping_json)
                    
                    # Validate that the mapping is a dictionary
                    if not isinstance(mapping, dict):
                        raise ValueError("Response is not a dictionary")
                    
                    return mapping  # Success!
                    
                except json.JSONDecodeError as e:
                    # Try to fix common JSON issues
                    fixed_json = self._attempt_json_fix(mapping_json)
                    if fixed_json:
                        try:
                            mapping = json.loads(fixed_json)
                            return mapping  # Fixed and parsed!
                        except:
                            pass
                    
                    # If we can't fix it, raise with details
                    error_msg = f"Failed to parse JSON (attempt {attempt + 1}/{max_retries}): {str(e)}"
                    if attempt < max_retries - 1:
                        print(f"⚠️  {error_msg}. Retrying...")
                        last_error = error_msg
                        continue
                    else:
                        raise Exception(f"{error_msg}\nResponse preview: {mapping_json[:300]}...")
            
            except json.JSONDecodeError as e:
                last_error = f"JSON parsing error: {str(e)}"
                if attempt < max_retries - 1:
                    print(f"⚠️  {last_error}. Retrying...")
                    continue
                raise Exception(last_error)
                
            except IndexError as e:
                last_error = f"Unexpected response structure: {str(e)}"
                raise Exception(last_error)
                
            except Exception as e:
                if "OPENAI_API_KEY" in str(e):
                    raise
                last_error = str(e)
                if attempt < max_retries - 1 and "parse" in str(e).lower():
                    print(f"⚠️  Error: {last_error}. Retrying...")
                    continue
                raise Exception(f"Error during OpenAI API call: {last_error}")
        
        # If we get here, all retries failed
        raise Exception(f"Failed after {max_retries} attempts. Last error: {last_error}")
    
    def _attempt_json_fix(self, json_str: str) -> Optional[str]:
        """
        Attempt to fix common JSON parsing issues
        
        Args:
            json_str: Potentially malformed JSON string
        
        Returns:
            Fixed JSON string or None if can't be fixed
        """
        try:
            # First, try to extract JSON from markdown code blocks (common with o1 models)
            if "```json" in json_str or "```" in json_str:
                # Extract content between ```json and ``` or between ``` and ```
                import re
                patterns = [
                    r'```json\s*(.*?)\s*```',
                    r'```\s*(.*?)\s*```',
                ]
                for pattern in patterns:
                    match = re.search(pattern, json_str, re.DOTALL)
                    if match:
                        json_str = match.group(1).strip()
                        break
            
            # Remove any leading/trailing explanatory text
            # Look for the first { and last }
            first_brace = json_str.find('{')
            last_brace = json_str.rfind('}')
            
            if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                json_str = json_str[first_brace:last_brace + 1]
            
            # Try to fix unterminated strings by adding closing quote and brace
            if json_str.count('"') % 2 != 0:
                # Odd number of quotes - likely unterminated string
                json_str = json_str.rstrip() + '"}'
            
            # Try to fix missing closing brace
            open_braces = json_str.count('{')
            close_braces = json_str.count('}')
            if open_braces > close_braces:
                json_str = json_str + '}' * (open_braces - close_braces)
            
            # Validate it parses
            json.loads(json_str)
            return json_str
        except:
            return None
    
    def validate_mapping(
        self,
        mapping: Dict[str, Optional[str]],
        df_headers: List[str]
    ) -> bool:
        """
        Validate that the mapping contains all required headers
        
        Args:
            mapping: The generated mapping dictionary
            df_headers: Original dataframe headers
        
        Returns:
            True if valid, False otherwise
        """
        return all(header in mapping for header in df_headers)
    
    def get_mapping_summary(self, mapping: Dict[str, Optional[str]]) -> str:
        """
        Generate a human-readable summary of the mapping
        
        Args:
            mapping: The generated mapping dictionary
        
        Returns:
            Formatted string summary
        """
        mapped_count = sum(1 for v in mapping.values() if v is not None)
        unmapped_count = sum(1 for v in mapping.values() if v is None)
        
        summary = f"\n{'='*60}\n"
        summary += f"MAPPING SUMMARY\n"
        summary += f"{'='*60}\n"
        summary += f"Total headers: {len(mapping)}\n"
        summary += f"Successfully mapped: {mapped_count}\n"
        summary += f"Unmapped: {unmapped_count}\n"
        summary += f"{'='*60}\n\n"
        
        summary += "MAPPED HEADERS:\n"
        for source, target in mapping.items():
            if target:
                summary += f"  {source} → {target}\n"
        
        if unmapped_count > 0:
            summary += "\nUNMAPPED HEADERS:\n"
            for source, target in mapping.items():
                if target is None:
                    summary += f"  {source}\n"
        
        return summary