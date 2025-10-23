"""
Multi-schema mapper: Map each file to multiple schemas
Every file gets mapped to every schema
"""

from pathlib import Path
from typing import List, Dict
import json
from .batch_mapping import BatchMappingPipeline

class MultiSchemaMapper:
    """
    Map each data file to multiple schemas
    Creates a cross-product: every file × every schema
    """
    
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.1):
        """
        Initialize the multi-schema mapper
        
        Args:
            model: OpenAI model to use (default: gpt-4o-mini for cost efficiency)
                   Supported models: gpt-4o, gpt-4o-mini, o1-preview, o1-mini, o1
            temperature: Temperature for LLM responses (lower = more deterministic)
                        Note: o1 models (o1-preview, o1-mini, o1) don't support temperature
        """
        self.batch = BatchMappingPipeline(model=model, temperature=temperature)
        self.all_results = {}
    
    def process_files_with_multiple_schemas(
        self,
        data_dir: str,
        schema_dir: str,
        num_samples: int = 5,
        generate_descriptions: bool = True,
        output_file: str = "multi_schema_results.json",
        recursive: bool = False
    ) -> Dict:
        """
        Process every file in data_dir with every schema in schema_dir
        
        Args:
            data_dir: Directory containing data files
            schema_dir: Directory containing schema files
            num_samples: Number of sample rows per column
            generate_descriptions: Whether to generate file descriptions
            output_file: Path to save results
            recursive: Search subdirectories for data files
        
        Returns:
            Results dictionary with structure:
            {
                "file1.csv": {
                    "schema1.yaml": {mapping, description, ...},
                    "schema2.yaml": {mapping, description, ...}
                },
                "file2.csv": {...}
            }
        """
        print("="*80)
        print("MULTI-SCHEMA MAPPING")
        print("Each file will be mapped to EVERY schema")
        print("="*80)
        
        # Discover files
        data_path = Path(data_dir)
        if not data_path.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        
        file_extensions = ['.csv', '.xlsx', '.xls', '.xlsm']
        files = []
        
        if recursive:
            for ext in file_extensions:
                files.extend(data_path.rglob(f"*{ext}"))
        else:
            for ext in file_extensions:
                files.extend(data_path.glob(f"*{ext}"))
        
        files = [str(f) for f in sorted(files)]
        
        if not files:
            raise ValueError(f"No data files found in {data_dir}")
        
        print(f"\n📁 Found {len(files)} data files:")
        for f in files:
            print(f"   - {Path(f).name}")
        
        # Discover schemas
        schema_path = Path(schema_dir)
        if not schema_path.exists():
            raise FileNotFoundError(f"Schema directory not found: {schema_dir}")
        
        schemas = []
        for ext in ['.yaml', '.yml']:
            schemas.extend(schema_path.glob(f"*{ext}"))
        
        schemas = [str(s) for s in sorted(schemas)]
        
        if not schemas:
            raise ValueError(f"No schema files found in {schema_dir}")
        
        print(f"\n📋 Found {len(schemas)} schemas:")
        for s in schemas:
            print(f"   - {Path(s).name}")
        
        # Calculate total combinations
        total_combinations = len(files) * len(schemas)
        print(f"\n🔄 Will create {total_combinations} mappings ({len(files)} files × {len(schemas)} schemas)")
        print("="*80)
        
        # Process every file with every schema
        results = {}
        combination_count = 0
        
        for file_path in files:
            file_name = Path(file_path).name
            results[file_name] = {}
            
            print(f"\n📄 Processing file: {file_name}")
            print("-" * 80)
            
            for schema_path in schemas:
                schema_name = Path(schema_path).name
                combination_count += 1
                
                print(f"   [{combination_count}/{total_combinations}] Mapping with schema: {schema_name}")
                
                try:
                    # Process single file with single schema
                    file_results = self.batch.process_files(
                        file_paths=[file_path],
                        yaml_path=schema_path,
                        num_samples=num_samples,
                        generate_descriptions=generate_descriptions
                    )
                    
                    # Extract result for this file
                    result = file_results.get(file_path, {})
                    
                    # Store under schema name
                    results[file_name][schema_name] = result
                    
                    # Print quick summary
                    if result.get('status') == 'success':
                        stats = result.get('mapping_stats', {})
                        print(f"      ✓ Success: {stats.get('mapped_columns', 0)}/{stats.get('total_columns', 0)} columns mapped")
                    else:
                        print(f"      ✗ Failed: {result.get('error', 'Unknown error')[:50]}...")
                
                except Exception as e:
                    print(f"      ✗ Error: {str(e)[:50]}...")
                    results[file_name][schema_name] = {
                        "status": "error",
                        "error": str(e),
                        "mapping": None,
                        "description": None
                    }
        
        # Save results
        print(f"\n{'='*80}")
        print("SAVING RESULTS")
        print(f"{'='*80}")
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"✓ Results saved to: {output_file}")
        
        # Generate summary
        self._print_summary(results)
        
        self.all_results = results
        return results
    
    def _print_summary(self, results: Dict):
        """Print summary of results"""
        print(f"\n{'='*80}")
        print("SUMMARY")
        print(f"{'='*80}\n")
        
        total_files = len(results)
        total_schemas = len(next(iter(results.values()))) if results else 0
        total_combinations = total_files * total_schemas
        
        # Count successes and failures
        successful = 0
        failed = 0
        
        for file_results in results.values():
            for schema_result in file_results.values():
                if schema_result.get('status') == 'success':
                    successful += 1
                else:
                    failed += 1
        
        print(f"Files processed: {total_files}")
        print(f"Schemas used: {total_schemas}")
        print(f"Total combinations: {total_combinations}")
        print(f"Successful mappings: {successful}")
        print(f"Failed mappings: {failed}")
        print(f"Success rate: {(successful/total_combinations*100):.1f}%")
        
        # Per-file summary
        print(f"\n{'='*80}")
        print("PER-FILE SUMMARY")
        print(f"{'='*80}\n")
        
        for file_name, file_results in results.items():
            file_success = sum(1 for r in file_results.values() if r.get('status') == 'success')
            file_total = len(file_results)
            
            print(f"{file_name}:")
            print(f"  Mapped to {file_success}/{file_total} schemas successfully")
            
            # Show which schemas succeeded
            for schema_name, result in file_results.items():
                if result.get('status') == 'success':
                    stats = result.get('mapping_stats', {})
                    print(f"    ✓ {schema_name}: {stats.get('mapping_rate', 'N/A')}")
                else:
                    print(f"    ✗ {schema_name}: Failed")
            print()
    
    def get_results(self) -> Dict:
        """Get all results"""
        return self.all_results
    
    def get_best_schema_per_file(self) -> Dict[str, str]:
        """
        For each file, determine which schema had the best mapping rate
        
        Returns:
            Dictionary mapping file names to best schema names
        """
        best_schemas = {}
        
        for file_name, file_results in self.all_results.items():
            best_schema = None
            best_rate = 0
            
            for schema_name, result in file_results.items():
                if result.get('status') == 'success':
                    stats = result.get('mapping_stats', {})
                    mapped = stats.get('mapped_columns', 0)
                    total = stats.get('total_columns', 1)
                    rate = mapped / total
                    
                    if rate > best_rate:
                        best_rate = rate
                        best_schema = schema_name
            
            best_schemas[file_name] = {
                "best_schema": best_schema,
                "mapping_rate": f"{best_rate*100:.1f}%"
            }
        
        return best_schemas
    
    def export_by_schema(self, output_dir: str = "results_by_schema"):
        """
        Export results grouped by schema
        Creates one file per schema with all file mappings
        
        Args:
            output_dir: Directory to save schema-specific results
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Reorganize data by schema
        by_schema = {}
        
        for file_name, file_results in self.all_results.items():
            for schema_name, result in file_results.items():
                if schema_name not in by_schema:
                    by_schema[schema_name] = {}
                by_schema[schema_name][file_name] = result
        
        # Save each schema's results
        for schema_name, schema_results in by_schema.items():
            schema_file = output_path / f"{Path(schema_name).stem}_results.json"
            
            with open(schema_file, 'w') as f:
                json.dump(schema_results, f, indent=2)
            
            print(f"✓ Saved {schema_name} results to: {schema_file}")
    
    def export_by_file(self, output_dir: str = "results_by_file"):
        """
        Export results grouped by file
        Creates one file per data file with all schema mappings
        
        Args:
            output_dir: Directory to save file-specific results
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        for file_name, file_results in self.all_results.items():
            result_file = output_path / f"{Path(file_name).stem}_schemas.json"
            
            with open(result_file, 'w') as f:
                json.dump(file_results, f, indent=2)
            
            print(f"✓ Saved {file_name} results to: {result_file}")
    
    def compare_schemas(self, file_name: str):
        """
        Compare all schema mappings for a specific file
        
        Args:
            file_name: Name of the file to compare
        """
        if file_name not in self.all_results:
            print(f"File not found: {file_name}")
            return
        
        print(f"\n{'='*80}")
        print(f"SCHEMA COMPARISON FOR: {file_name}")
        print(f"{'='*80}\n")
        
        file_results = self.all_results[file_name]
        
        for schema_name, result in file_results.items():
            print(f"\n{schema_name}:")
            print("-" * 40)
            
            if result.get('status') == 'success':
                stats = result.get('mapping_stats', {})
                print(f"Status: ✓ Success")
                print(f"Mapping rate: {stats.get('mapping_rate', 'N/A')}")
                print(f"Mapped columns: {stats.get('mapped_columns', 0)}/{stats.get('total_columns', 0)}")
                
                if result.get('description'):
                    desc = result['description'][:100] + "..." if len(result['description']) > 100 else result['description']
                    print(f"Description: {desc}")
                
                # Show sample mappings
                mapping = result.get('mapping', {})
                mapped = {k: v for k, v in mapping.items() if v is not None}
                if mapped:
                    print(f"\nSample mappings (first 3):")
                    for i, (source, target) in enumerate(list(mapped.items())[:3], 1):
                        print(f"  {i}. {source} → {target}")
            else:
                print(f"Status: ✗ Failed")
                print(f"Error: {result.get('error', 'Unknown')}")


def quick_multi_schema_mapping(data_dir: str, schema_dir: str, output_file: str = "multi_schema_results.json"):
    """
    Quick function to map all files to all schemas
    
    Args:
        data_dir: Directory with data files
        schema_dir: Directory with schema files
        output_file: Where to save results
    
    Returns:
        Results dictionary
    """
    mapper = MultiSchemaMapper()
    return mapper.process_files_with_multiple_schemas(
        data_dir=data_dir,
        schema_dir=schema_dir,
        output_file=output_file
    )


if __name__ == "__main__":
    # Example usage
    print("""
Multi-Schema Mapping Example
============================

This will map EVERY file to EVERY schema.

Example:
  Files: file1.csv, file2.csv
  Schemas: schema1.yaml, schema2.yaml
  
  Results in 4 mappings:
    - file1.csv × schema1.yaml
    - file1.csv × schema2.yaml
    - file2.csv × schema1.yaml
    - file2.csv × schema2.yaml
""")
    
    # Uncomment to run:
    # quick_multi_schema_mapping("data", "schemas", "results.json")