import pandas as pd
import requests
import io

def download_and_filter_pincodes():
    url = "https://raw.githubusercontent.com/dropdevrahul/pincodes-india/main/pincode.csv"
    print(f"Downloading data from {url}...")

    response = requests.get(url)
    if response.status_code == 200:
        # Use StringIO to read the CSV data
        df = pd.read_csv(io.StringIO(response.text))

        # Filter for Andhra Pradesh
        # Note: The column name might vary, but usually it's 'state' or 'StateName'
        # Let's check columns first
        print("Columns found:", df.columns.tolist())

        # Normalize column names to lowercase for easier filtering
        df.columns = [c.strip() for c in df.columns]

        # Look for 'state' column
        state_col = next((c for c in df.columns if 'state' in c.lower()), None)
        district_col = next((c for c in df.columns if 'district' in c.lower()), None)
        pincode_col = next((c for c in df.columns if 'pincode' in c.lower()), None)

        if state_col:
            ap_pincodes = df[df[state_col].str.contains('Andhra Pradesh', case=False, na=False)]

            # Select relevant columns: Pincode, District, State
            output_columns = []
            if pincode_col: output_columns.append(pincode_col)
            if district_col: output_columns.append(district_col)
            if state_col: output_columns.append(state_col)

            ap_pincodes = ap_pincodes[output_columns].drop_duplicates()

            # Save to CSV
            output_file = "andhra_pradesh_pincodes.csv"
            ap_pincodes.to_csv(output_file, index=False)
            print(f"Successfully saved {len(ap_pincodes)} pincodes to {output_file}")

            # Also generate a JS object format for app.js if needed
            return ap_pincodes
        else:
            print("Could not find state column.")
    else:
        print(f"Failed to download. Status code: {response.status_code}")

if __name__ == "__main__":
    download_and_filter_pincodes()
