"""
run_batch_evaluation.py
-----------------------
Automation script for batch evaluation of the trained MLP flight delay prediction model.
Generates a stylized Excel file directly onto the user's Desktop.
"""

import json
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from neural_net import one_hot_encode, build_dictionaries, forward
import os 

# --- ავტომატურად პოულობს შენი სამუშაო მაგიდის (Desktop) მისამართს ---
DESKTOP_PATH = os.path.join(os.path.expanduser("~"), "Desktop")
OUTPUT_EXCEL_PATH = os.path.join(DESKTOP_PATH, "batch_evaluation_results.xlsx")

MODEL_PATH = "model.json"


def load_model_and_metadata(model_path):
    with open(model_path, 'r') as f:
        data = json.load(f)

    net = {
        'nx': data['nx'], 'nz': data['nz'], 'ny': data['ny'],
        'wzx': data['wzx'], 'wyz': data['wyz'],
        'x': [], 'z': [], 'y': [], 'dz': [], 'dy': []
    }
    return (net,
            data['carrier_dict'],
            data['airport_lookup'],
            data['route_distances'],
            data['exclude_attrs'])


def build_input_vector_batch(month, day, crs_time, carrier, origin, dest, distance,
                           origin_weather, dest_weather,
                           carrier_dict, airport_lookup, exclude_attrs):
    origin_info = airport_lookup.get(origin, {'log_traffic': 4.0, 'is_hub': 0, 'is_europe': 0})
    dest_info   = airport_lookup.get(dest,   {'log_traffic': 4.0, 'is_hub': 0, 'is_europe': 0})

    hours       = crs_time // 100
    minutes     = crs_time % 100
    crs_minutes = hours * 60 + minutes

    month_norm          = month / 12.0
    day_norm            = day   / 7.0
    time_norm           = crs_minutes / (24.0 * 60.0)
    distance_norm       = distance / 3000.0
    origin_log_norm     = origin_info['log_traffic'] / 5.0
    dest_log_norm       = dest_info['log_traffic']   / 5.0
    origin_weather_norm = origin_weather / 3.0
    dest_weather_norm   = dest_weather   / 3.0

    carrier_vec = one_hot_encode(carrier, carrier_dict)

    vec = []
    if 'Month'               not in exclude_attrs: vec.append(month_norm)
    if 'DayOfWeek'           not in exclude_attrs: vec.append(day_norm)
    if 'CRSDepTime'          not in exclude_attrs: vec.append(time_norm)
    if 'Distance'            not in exclude_attrs: vec.append(distance_norm)
    if 'Origin_Log_Traffic'  not in exclude_attrs: vec.append(origin_log_norm)
    if 'Origin_IsHub'        not in exclude_attrs: vec.append(float(origin_info['is_hub']))
    if 'Origin_IsEurope'     not in exclude_attrs: vec.append(float(origin_info['is_europe']))
    if 'Dest_Log_Traffic'    not in exclude_attrs: vec.append(dest_log_norm)
    if 'Dest_IsHub'          not in exclude_attrs: vec.append(float(dest_info['is_hub']))
    if 'Dest_IsEurope'       not in exclude_attrs: vec.append(float(dest_info['is_europe']))
    if 'Origin_Weather_Risk' not in exclude_attrs: vec.append(origin_weather_norm)
    if 'Dest_Weather_Risk'   not in exclude_attrs: vec.append(dest_weather_norm)
    if 'UniqueCarrier'       not in exclude_attrs: vec.extend(carrier_vec)

    return vec, origin_info, dest_info


def main():
    print("[INFO] Starting batch evaluation pipeline for Excel generation...")

    try:
        net, carrier_dict, airport_lookup, route_distances, exclude_attrs = \
            load_model_and_metadata(MODEL_PATH)

        test_cases = []

        # BLOCK 1: Weather Tests
        weather_tests = [
            ("Clear weather both ends", 1, 4, 1200, "AA", "ATL", "ORD", None, 0, 0),
            ("Low weather at origin", 1, 4, 1200, "AA", "ATL", "ORD", None, 1, 0),
            ("Low weather at destination", 1, 4, 1200, "AA", "ATL", "ORD", None, 0, 1),
            ("Moderate weather both ends", 1, 4, 1200, "AA", "ATL", "ORD", None, 2, 2),
            ("High weather both ends", 1, 4, 1200, "AA", "ATL", "ORD", None, 3, 3),
        ]
        test_cases.extend(weather_tests)

        # BLOCK 2: Hourly Tests
        hourly_tests = [
            ("Early morning departure (5 AM)", 1, 4, 500, "AA", "ATL", "ORD", None, 0, 0),
            ("Morning departure (9 AM)", 1, 4, 900, "AA", "ATL", "ORD", None, 0, 0),
            ("Noon departure (12 PM)", 1, 4, 1200, "AA", "ATL", "ORD", None, 0, 0),
            ("Afternoon departure (4 PM)", 1, 4, 1600, "AA", "ATL", "ORD", None, 0, 0),
            ("Evening departure (8 PM)", 1, 4, 2000, "AA", "ATL", "ORD", None, 0, 0),
        ]
        test_cases.extend(hourly_tests)

        # BLOCK 3: Seasonal Tests
        seasonal_tests = [
            ("January (winter)", 1, 4, 1200, "AA", "ATL", "ORD", None, 0, 0),
            ("April (spring)", 4, 4, 1200, "AA", "ATL", "ORD", None, 0, 0),
            ("July (summer)", 7, 4, 1200, "AA", "ATL", "ORD", None, 0, 0),
            ("October (fall)", 10, 4, 1200, "AA", "ATL", "ORD", None, 0, 0),
            ("December (winter)", 12, 4, 1200, "AA", "ATL", "ORD", None, 0, 0),
        ]
        test_cases.extend(seasonal_tests)

        # BLOCK 4: Carrier Tests
        available_carriers = list(carrier_dict.keys())
        carrier_tests = []
        for i in range(min(5, len(available_carriers))):
            carrier = available_carriers[i]
            carrier_tests.append((f"Carrier {carrier} test", 1, 4, 1200, carrier, "ATL", "ORD", None, 0, 0))
        while len(carrier_tests) < 5:
            carrier_tests.append(carrier_tests[-1])
        test_cases.extend(carrier_tests)

        # BLOCK 5: Edge Cases
        edge_tests = [
            ("Minimum time (00:00)", 1, 4, 0, "AA", "ATL", "ORD", None, 0, 0),
            ("Maximum time (23:59)", 1, 4, 2359, "AA", "ATL", "ORD", None, 0, 0),
            ("Minimum distance (short route)", 1, 4, 1200, "AA", "ATL", "ORD", 50.0, 0, 0),
            ("Maximum distance (long route)", 1, 4, 1200, "AA", "ATL", "ORD", 3000.0, 0, 0),
            ("Combined high risk factors", 7, 4, 1500, "AA", "ATL", "ORD", 2000.0, 3, 3),
        ]
        test_cases.extend(edge_tests)

        results_list = []

        for i, (description, month, day, crs_time, carrier, origin, dest, distance, origin_weather, dest_weather) in enumerate(test_cases, 1):
            block_num = ((i-1) // 5) + 1

            if distance is None:
                route_key = f"{origin}-{dest}"
                distance = route_distances.get(route_key, 1200.0)

            input_vec, origin_info, dest_info = build_input_vector_batch(
                month, day, crs_time, carrier, origin, dest, distance,
                origin_weather, dest_weather,
                carrier_dict, airport_lookup, exclude_attrs
            )

            forward(net, input_vec)
            prob_delayed = net['y'][1]

            prob_percent = prob_delayed * 100
            status = "დაგვიანდება" if prob_delayed >= 0.5 else "დროულად"
            time_str = f"{crs_time:04d}"

            results_list.append({
                "ბლოკი": block_num,
                "ქეისის აღწერა": description,
                "თვე": month,
                "დღე": day,
                "დრო": time_str,
                "ავიაკომპანია": carrier,
                "გამგზ.": origin,
                "დანიშნ.": dest,
                "მანძილი": int(distance),
                "გამგზ. ამინდი": origin_weather,
                "დანიშნ. ამინდი": dest_weather,
                "ალბათობა (%)": round(prob_percent, 1),
                "სტატუსი": status
            })

        # --- Excel Formatting ---
        wb = Workbook()
        ws = wb.active
        ws.title = "Evaluation Results"

        headers = list(results_list[0].keys())
        ws.append(headers)

        for row in results_list:
            ws.append(list(row.values()))

        font_family = "Sylfaen"
        header_fill = PatternFill(start_color="333333", end_color="333333", fill_type="solid")
        header_font = Font(name=font_family, size=11, bold=True, color="FFFFFF")
        data_font = Font(name=font_family, size=10)
        
        green_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
        red_fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
        
        thin_border = Border(
            left=Side(style='thin', color='D9D9D9'), right=Side(style='thin', color='D9D9D9'),
            top=Side(style='thin', color='D9D9D9'), bottom=Side(style='thin', color='D9D9D9')
        )

        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")

        for row in ws.iter_rows(min_row=2, max_row=len(results_list)+1):
            for cell in row:
                cell.font = data_font
                cell.border = thin_border
                cell.alignment = Alignment(horizontal="center" if cell.column != 2 else "left", vertical="center")
                
                if cell.column == 13:
                    if cell.value == "დროულად":
                        cell.fill = green_fill
                        cell.font = Font(name=font_family, size=10, color="375623", bold=True)
                    else:
                        cell.fill = red_fill
                        cell.font = Font(name=font_family, size=10, color="C65911", bold=True)

        for col in ws.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = col[0].column_letter
            ws.column_dimensions[col_letter].width = max(max_len + 3, 10)

        # ფაილის შენახვა პირდაპირ Desktop-ზე
        wb.save(OUTPUT_EXCEL_PATH)
        print("\n" + "="*70)
        print(f"[SUCCESS] ექსელის ფაილი შეიქმნა და დევს პირდაპირ შენს DESKTOP-ზე!")
        print(f"[FILE NAME] ფაილის სახელია: batch_evaluation_results.xlsx")
        print("="*70 + "\n")

    except FileNotFoundError as e:
        print(f"[ERROR] File not found: {e}")
    except Exception as e:
        print(f"[ERROR] An error occurred: {e}")


if __name__ == "__main__":
    main()