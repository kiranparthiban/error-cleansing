from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import pandas as pd
import json
import io
from typing import Dict, List, Any, Optional
from datetime import datetime
import re
from difflib import SequenceMatcher
import numpy as np
from decimal import Decimal

app = FastAPI(title="Data Cleansing Platform", version="1.0.0")

def convert_to_serializable(obj):
    """Convert numpy/pandas types to JSON serializable types"""
    if isinstance(obj, pd.DataFrame):
        return obj.astype(str).to_dict('records')
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Series):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    else:
        return obj

class DataCleanser:
    def __init__(self):
        # Define expected formats for different field types
        self.format_patterns = {
            'email': r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$',
            'phone': r'^\+?[\d\s\-\(\)]{10,15}$',
            'date': r'^\d{4}-\d{2}-\d{2}$',
            'currency': r'^[A-Z]{3}$',
            'amount': r'^\d+\.?\d*$',
            'tranId': r'^[A-Z]{2}\d{4,}$',
            'entity': r'^[A-Z]{4}\d{2,}$',
            'item': r'^[A-Z]{4}\d{3,}$'
        }
        
        # Define expected field lengths
        self.length_constraints = {
            'tranId': {'min': 6, 'max': 10},
            'entity': {'min': 6, 'max': 8},
            'currency': {'min': 3, 'max': 3},
            'memo': {'min': 5, 'max': 100},
            'itemList.item': {'min': 7, 'max': 10},
            'itemList.description': {'min': 5, 'max': 50}
        }

    def detect_missing_values(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect and handle missing values"""
        missing_info = {}
        corrections = []
        
        for column in df.columns:
            missing_count = df[column].isnull().sum() + (df[column] == '').sum()
            if missing_count > 0:
                missing_info[column] = missing_count
                
                # Fill all missing values with 'N/A'
                df[column] = df[column].fillna('N/A')
                df[column] = df[column].replace('', 'N/A')
                corrections.append(f"Filled {missing_count} missing values in {column} with 'N/A'")
        
        return {
            'missing_fields': missing_info,
            'corrections_made': corrections,
            'total_missing': sum(missing_info.values()) if missing_info else 0
        }

    def detect_format_errors(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect and correct format errors"""
        format_errors = {}
        corrections = []
        
        for column in df.columns:
            column_errors = []
            
            # Check specific format patterns
            if 'date' in column.lower():
                pattern = self.format_patterns['date']
                for idx, value in df[column].items():
                    if pd.notna(value) and not re.match(pattern, str(value)):
                        column_errors.append(f"Row {idx}: Invalid date format '{value}'")
                        # Try to fix common date formats
                        try:
                            fixed_date = pd.to_datetime(str(value)).strftime('%Y-%m-%d')
                            df.at[idx, column] = fixed_date
                            corrections.append(f"Fixed date format in row {idx}, column {column}: '{value}' -> '{fixed_date}'")
                        except:
                            df.at[idx, column] = datetime.now().strftime('%Y-%m-%d')
                            corrections.append(f"Replaced invalid date in row {idx}, column {column} with current date")
            
            elif column == 'currency':
                pattern = self.format_patterns['currency']
                for idx, value in df[column].items():
                    if pd.notna(value) and not re.match(pattern, str(value)):
                        column_errors.append(f"Row {idx}: Invalid currency format '{value}'")
                        df.at[idx, column] = 'USD'  # Default currency
                        corrections.append(f"Fixed currency format in row {idx}: '{value}' -> 'USD'")
            
            elif column == 'tranId':
                pattern = self.format_patterns['tranId']
                for idx, value in df[column].items():
                    if pd.notna(value) and not re.match(pattern, str(value)):
                        column_errors.append(f"Row {idx}: Invalid transaction ID format '{value}'")
                        # Generate a proper format
                        fixed_id = f"SO{str(value).replace('SO', '').zfill(4)}"
                        df.at[idx, column] = fixed_id
                        corrections.append(f"Fixed transaction ID format in row {idx}: '{value}' -> '{fixed_id}'")
            
            if column_errors:
                format_errors[column] = column_errors
        
        return {
            'format_errors': format_errors,
            'corrections_made': corrections,
            'total_errors': sum(len(errors) for errors in format_errors.values())
        }

    def detect_length_mismatches(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect and correct length mismatches"""
        length_errors = {}
        corrections = []
        
        for column, constraints in self.length_constraints.items():
            if column in df.columns:
                column_errors = []
                min_len, max_len = constraints['min'], constraints['max']
                
                for idx, value in df[column].items():
                    if pd.notna(value):
                        value_str = str(value)
                        if len(value_str) < min_len:
                            column_errors.append(f"Row {idx}: Value too short '{value}' (min: {min_len})")
                            # Don't modify short values, just detect them
                        
                        elif len(value_str) > max_len:
                            column_errors.append(f"Row {idx}: Value too long '{value}' (max: {max_len})")
                            # Only truncate long values
                            fixed_value = value_str[:max_len]
                            df.at[idx, column] = fixed_value
                            corrections.append(f"Truncated long value in row {idx}, column {column}: '{value}' -> '{fixed_value}'")
                
                if column_errors:
                    length_errors[column] = column_errors
        
        return {
            'length_errors': length_errors,
            'corrections_made': corrections,
            'total_errors': sum(len(errors) for errors in length_errors.values())
        }

    def detect_duplicates(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect and handle duplicate records"""
        original_df = df.copy()
        
        # Exact duplicates - records that are 100% identical
        exact_duplicates = df.duplicated()
        exact_duplicate_count = exact_duplicates.sum()
        
        # Remove exact duplicates first
        corrections = []
        if exact_duplicate_count > 0:
            df_cleaned = df.drop_duplicates()
            corrections.append(f"Removed {exact_duplicate_count} exact duplicate records")
        else:
            df_cleaned = df.copy()
        
        # Near duplicates - only for records with SAME transaction ID but minor variations
        near_duplicates = []
        similarity_threshold = 0.9  # Higher threshold for more precision
        
        # Reset index to avoid index issues
        df_for_comparison = df_cleaned.reset_index(drop=True)
        
        rows_to_remove = []
        
        # Check for near duplicates only among records with the same tranId
        if 'tranId' in df_for_comparison.columns:
            # Group by tranId to find potential near duplicates
            tran_id_groups = df_for_comparison.groupby('tranId')
            
            for tran_id, group in tran_id_groups:
                if len(group) > 1:  # Only check groups with multiple records
                    group_indices = group.index.tolist()
                    
                    # Compare records within the same transaction ID group
                    for i in range(len(group_indices)):
                        for j in range(i + 1, len(group_indices)):
                            idx1, idx2 = group_indices[i], group_indices[j]
                            
                            # Calculate similarity across all fields except tranId (since they're the same)
                            similarity_scores = []
                            non_id_columns = [col for col in df_for_comparison.columns if col != 'tranId']
                            
                            for col in non_id_columns:
                                val1 = str(df_for_comparison.iloc[idx1][col])
                                val2 = str(df_for_comparison.iloc[idx2][col])
                                if pd.notna(df_for_comparison.iloc[idx1][col]) and pd.notna(df_for_comparison.iloc[idx2][col]):
                                    similarity = SequenceMatcher(None, val1, val2).ratio()
                                    similarity_scores.append(similarity)
                            
                            if similarity_scores and np.mean(similarity_scores) > similarity_threshold:
                                near_duplicates.append({
                                    'row1': idx1,
                                    'row2': idx2,
                                    'tranId': tran_id,
                                    'similarity': np.mean(similarity_scores)
                                })
                                # Mark the second occurrence for removal
                                if idx2 not in rows_to_remove:
                                    rows_to_remove.append(idx2)
                                    corrections.append(f"Removed near-duplicate record at row {idx2} for transaction {tran_id} (similarity: {np.mean(similarity_scores):.2f})")
        
        # Remove near duplicates
        if rows_to_remove:
            df_final = df_for_comparison.drop(df_for_comparison.index[rows_to_remove])
        else:
            df_final = df_for_comparison
        
        return {
            'exact_duplicates': exact_duplicate_count,
            'near_duplicates': len(near_duplicates),
            'corrections_made': corrections,
            'cleaned_dataframe': df_final,
            'total_duplicates': exact_duplicate_count + len(near_duplicates)
        }

    def cleanse_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Main method to cleanse data by detecting and fixing all error types"""
        results = {
            'original_record_count': len(df),
            'errors_detected': {},
            'corrections_applied': [],
            'summary': {}
        }
        
        # 1. Handle missing values
        missing_results = self.detect_missing_values(df)
        results['errors_detected']['missing_values'] = missing_results
        results['corrections_applied'].extend(missing_results['corrections_made'])
        
        # 2. Handle format errors
        format_results = self.detect_format_errors(df)
        results['errors_detected']['format_errors'] = format_results
        results['corrections_applied'].extend(format_results['corrections_made'])
        
        # 3. Handle length mismatches
        length_results = self.detect_length_mismatches(df)
        results['errors_detected']['length_mismatches'] = length_results
        results['corrections_applied'].extend(length_results['corrections_made'])
        
        # 4. Handle duplicates (this might change the dataframe size)
        duplicate_results = self.detect_duplicates(df)
        results['errors_detected']['duplicates'] = duplicate_results
        results['corrections_applied'].extend(duplicate_results['corrections_made'])
        
        # Use the cleaned dataframe from duplicate detection
        cleaned_df = duplicate_results['cleaned_dataframe']
        
        # Summary
        results['summary'] = {
            'total_errors_found': (
                missing_results['total_missing'] +
                format_results['total_errors'] +
                length_results['total_errors'] +
                duplicate_results['total_duplicates']
            ),
            'total_corrections_made': len(results['corrections_applied']),
            'final_record_count': len(cleaned_df),
            'records_removed': len(df) - len(cleaned_df)
        }
        
        # Convert numpy types to native Python types for JSON serialization
        results['cleaned_data'] = cleaned_df.astype(str).to_dict('records')
        
        return results

# Initialize the cleanser
cleanser = DataCleanser()

@app.get("/")
async def root():
    return {"message": "Data Cleansing Platform API", "version": "1.0.0"}

@app.post("/cleanse")
async def cleanse_data(file: UploadFile = File(...)):
    """
    Upload a CSV or JSON file and get cleansed data with error analysis
    """
    try:
        # Read file content
        content = await file.read()
        
        # Determine file type and parse
        if file.filename.endswith('.csv'):
            df = pd.read_csv(io.StringIO(content.decode('utf-8')))
        elif file.filename.endswith('.json'):
            data = json.loads(content.decode('utf-8'))
            df = pd.DataFrame(data)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format. Please upload CSV or JSON files.")
        
        # Cleanse the data
        results = cleanser.cleanse_data(df)
        
        # Convert all results to JSON serializable format
        serializable_results = convert_to_serializable(results)
        
        return JSONResponse(content={
            "status": "success",
            "filename": file.filename,
            "cleansing_results": serializable_results
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
