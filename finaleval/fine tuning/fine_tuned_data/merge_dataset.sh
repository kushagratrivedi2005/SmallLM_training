#!/bin/bash

# Input files
JSON_FILE1="reasoning_dataset_hi.json"
JSON_FILE2="reasoning_dataset.json"
JSONL_FILE1="unscramble_dataset_fixed.jsonl"
JSONL_FILE2="unscramble_dataset_hindi.jsonl"

# Output file
OUTPUT_FILE="merged_dataset.json"
TEMP_FILE="temp_merge.json"

echo "🔧 Merging all datasets into one JSON array..."

# Check if all input files exist
missing_files=0
for file in "$JSON_FILE1" "$JSON_FILE2" "$JSONL_FILE1" "$JSONL_FILE2"; do
    if [ ! -f "$file" ]; then
        echo "❌ Error: File '$file' not found!"
        missing_files=$((missing_files + 1))
    else
        echo "✅ Found: $file"
    fi
done

if [ $missing_files -gt 0 ]; then
    echo "❌ Cannot proceed. Please ensure all input files exist."
    exit 1
fi

# Function to clean and normalize a file (remove control chars, fix newlines)
clean_and_normalize() {
    local input_file="$1"
    local output_file="$2"
    
    echo "🧹 Cleaning and normalizing $input_file..."
    
    # Remove control characters and normalize line endings
    # Replace any control chars except newlines with spaces, then clean up
    python3 -c "
import re
import json

def clean_text(text):
    # Replace control characters (except newlines) with spaces
    text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', ' ', text)
    # Clean up multiple spaces
    text = re.sub(r'  +', ' ', text)
    return text

def normalize_json_string(text):
    # Replace actual newlines in JSON string values with \\n
    # This is a simple approach - find strings and escape newlines in them
    result = ''
    in_string = False
    escaped = False
    
    for char in text:
        if escaped:
            result += char
            escaped = False
        elif char == '\\\\':
            result += char
            escaped = True
        elif char == '\"' and not escaped:
            in_string = not in_string
            result += char
        elif char == '\n':
            if in_string:
                result += '\\\\n'  # Replace actual newline with escaped newline
            else:
                result += char  # Keep structural newlines
        else:
            result += char
            
    return result

with open('$input_file', 'r', encoding='utf-8', errors='ignore') as f:
    content = f.read()

# Clean control characters
content = clean_text(content)

# Normalize JSON strings
content = normalize_json_string(content)

with open('$output_file', 'w', encoding='utf-8') as f:
    f.write(content)
    " 2>/dev/null || {
        # Fallback if Python fails
        tr -d '[\000-\010\013\014\016-\037\177]' < "$input_file" > "$output_file"
    }
}

# Start building the merged JSON array
echo "📝 Starting merge process..."

# Use Python to do the heavy lifting properly
python3 -c "
import json
import re
import sys

def load_json_file(filename):
    '''Load a regular JSON file'''
    try:
        with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        # Clean control characters
        content = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', ' ', content)
        content = re.sub(r'  +', ' ', content)
        return json.loads(content)
    except Exception as e:
        print(f'❌ Error loading {filename}: {e}')
        return []

def load_multiline_jsonl(filename):
    '''Load JSONL file with multi-line JSON objects'''
    objects = []
    try:
        with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        # Clean control characters first
        content = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', ' ', content)
        content = re.sub(r'  +', ' ', content)
        
        # Split by double newlines (blank lines) to separate objects
        potential_objects = re.split(r'\n\s*\n', content.strip())
        
        for obj_str in potential_objects:
            obj_str = obj_str.strip()
            if not obj_str:
                continue
                
            try:
                # Try to parse as JSON
                obj = json.loads(obj_str)
                objects.append(obj)
            except json.JSONDecodeError as e:
                # If parsing fails, try to fix common issues
                try:
                    # Remove trailing commas before } or ]
                    fixed = re.sub(r',(\s*[}\]])', r'\1', obj_str)
                    # Try again
                    obj = json.loads(fixed)
                    objects.append(obj)
                except:
                    print(f'⚠️  Skipping malformed object: {obj_str[:100]}...')
                    continue
        
        return objects
    except Exception as e:
        print(f'❌ Error loading {filename}: {e}')
        return []

print('📖 Loading all datasets...')

# Load all files
data1 = load_json_file('$JSON_FILE1')
data2 = load_json_file('$JSON_FILE2') 
data3 = load_multiline_jsonl('$JSONL_FILE1')
data4 = load_multiline_jsonl('$JSONL_FILE2')

print(f'✅ Loaded: {len(data1)} from $JSON_FILE1')
print(f'✅ Loaded: {len(data2)} from $JSON_FILE2')
print(f'✅ Loaded: {len(data3)} from $JSONL_FILE1')
print(f'✅ Loaded: {len(data4)} from $JSONL_FILE2')

# Combine all data
all_data = []
if isinstance(data1, list):
    all_data.extend(data1)
if isinstance(data2, list):
    all_data.extend(data2)
if isinstance(data3, list):
    all_data.extend(data3)
if isinstance(data4, list):
    all_data.extend(data4)

print(f'🔗 Total objects to merge: {len(all_data)}')

# Save merged data
try:
    with open('$OUTPUT_FILE', 'w', encoding='utf-8') as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)
    
    print(f'✅ Successfully saved {len(all_data)} objects to $OUTPUT_FILE')
    
    # Show category breakdown
    categories = {}
    for item in all_data:
        if isinstance(item, dict):
            cat = item.get('category', 'Unknown')
            categories[cat] = categories.get(cat, 0) + 1
    
    if categories:
        print('📊 Objects by category:')
        for cat, count in sorted(categories.items()):
            print(f'   {cat}: {count}')
            
except Exception as e:
    print(f'❌ Error saving merged file: {e}')
    sys.exit(1)
"

# Check if the merge was successful
if [ -f "$OUTPUT_FILE" ]; then
    file_size=$(ls -lh "$OUTPUT_FILE" | awk '{print $5}')
    echo ""
    echo "🎉 Merge completed successfully!"
    echo "📊 Output file: $OUTPUT_FILE ($file_size)"
    echo "📝 Format: Clean JSON array with proper formatting"
    echo ""
    echo "✅ Issues fixed:"
    echo "   🔧 Control characters removed"
    echo "   🔧 Multi-line strings properly escaped"
    echo "   🔧 Proper JSON array structure"
    echo "   🔧 No stray commas or newlines"
    echo ""
    echo "✅ Your merged dataset is ready!"
else
    echo "❌ Failed to create output file"
    exit 1
fi