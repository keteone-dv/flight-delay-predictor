"""
predict.py
----------
Loads the trained model from model.json, prompts the user to enter
flight details, and prints the probability of delay.

- Distance is looked up automatically from the training data.
- Weather risks are entered manually by the user (dynamic input).
- Origin and Dest are NOT one-hot encoded (removed per refactor).
- Input vector size: exactly 22 neurons.

Run after training:
    python predict.py
"""

import sys
import io
import json
from neural_net import forward, one_hot_encode

# Fix Windows console encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

MODEL_PATH = "model.json"

DAY_NAMES = {
    "1": "Monday",   "2": "Tuesday", "3": "Wednesday",
    "4": "Thursday", "5": "Friday",  "6": "Saturday", "7": "Sunday"
}

DEFAULT_DISTANCE = 1200.0  # fallback if route not in training data


# -- Model loading -------------------------------------------------------------
def load_model(path):
    with open(path, 'r') as f:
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


# -- Input helpers -------------------------------------------------------------
def ask_int(prompt, lo, hi):
    while True:
        try:
            val = int(input(prompt).strip())
            if lo <= val <= hi:
                return val
            print(f"  [!]  Please enter a number between {lo} and {hi}.")
        except ValueError:
            print("  [!]  Numbers only, please.")

def ask_choice(prompt, valid_set, label="option"):
    while True:
        val = input(prompt).strip().upper()
        if val in valid_set:
            return val
        print(f"  [!]  Unknown {label}. Known values: {', '.join(sorted(valid_set))}")


# -- Feature builder -----------------------------------------------------------
def build_input_vector(month, day, crs_time, carrier, origin, dest, distance,
                       origin_weather, dest_weather,
                       carrier_dict, airport_lookup, exclude_attrs):
    """
    Build the 22-neuron input vector.
    origin_weather and dest_weather are raw integers (0-3) entered by the user.
    They are scaled by /3.0 here before entering the vector.
    airport_lookup provides log_traffic, is_hub, is_europe only (no weather).
    """
    origin_info = airport_lookup.get(origin, {'log_traffic': 4.0, 'is_hub': 0, 'is_europe': 0})
    dest_info   = airport_lookup.get(dest,   {'log_traffic': 4.0, 'is_hub': 0, 'is_europe': 0})

    hours       = crs_time // 100
    minutes     = crs_time % 100
    crs_minutes = hours * 60 + minutes

    # Min-Max normalization - all features strictly bounded [0.0, 1.0]
    month_norm          = month / 12.0
    day_norm            = day   / 7.0
    time_norm           = crs_minutes / (24.0 * 60.0)
    distance_norm       = distance / 3000.0
    origin_log_norm     = origin_info['log_traffic'] / 5.0
    dest_log_norm       = dest_info['log_traffic']   / 5.0
    origin_weather_norm = origin_weather / 3.0        # Rule 2 + Rule 3: scale by /3.0
    dest_weather_norm   = dest_weather   / 3.0        # Rule 2 + Rule 3: scale by /3.0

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


# -- Main ----------------------------------------------------------------------
def main():
    try:
        net, carrier_dict, airport_lookup, route_distances, exclude_attrs = \
            load_model(MODEL_PATH)
    except FileNotFoundError:
        print(f"[ERROR] Model file '{MODEL_PATH}' not found.")
        print("        Please run train.py first.")
        return

    print()
    print("+--------------------------------------------------+")
    print("|      FLIGHT DELAY PROBABILITY PREDICTOR         |")
    print("+--------------------------------------------------+")
    print("  Enter your flight details below.\n")

    # -- Collect user inputs ---------------------------------------------------
    month    = ask_int("  Month of flight     (1-12)          : ", 1, 12)

    print("  Day of week          (1=Mon ... 7=Sun)")
    day      = ask_int("                                       : ", 1, 7)

    print("  Departure time       (HHMM, e.g. 1430 = 2:30 PM)")
    crs_time = ask_int("                                       : ", 0, 2359)

    print(f"  Known carriers: {', '.join(sorted(carrier_dict.keys()))}")
    carrier = ask_choice(
        "  Carrier code         (e.g. WN, AA)   : ",
        set(carrier_dict.keys()), label="carrier"
    )

    print(f"  Known origins:  {', '.join(sorted(airport_lookup.keys()))}")
    origin = ask_choice(
        "  Origin airport       (e.g. JFK)      : ",
        set(airport_lookup.keys()), label="origin airport"
    )

    print(f"  Known destinations: {', '.join(sorted(airport_lookup.keys()))}")
    dest = ask_choice(
        "  Destination airport  (e.g. LAX)      : ",
        set(airport_lookup.keys()), label="destination airport"
    )

    # -- Dynamic weather risk inputs (Rule 3) ----------------------------------
    print("  Weather risk scale: 0=None  1=Low  2=Moderate  3=High")
    origin_weather = ask_int(
        "  Current Weather Risk at Origin  (0-3): ", 0, 3
    )
    dest_weather   = ask_int(
        "  Current Weather Risk at Dest    (0-3): ", 0, 3
    )

    # -- Auto-lookup distance from route table ---------------------------------
    route_key = f"{origin}-{dest}"
    distance  = route_distances.get(route_key, DEFAULT_DISTANCE)
    if route_key in route_distances:
        print(f"  Distance             : {distance:.0f} miles (auto)")
    else:
        print(f"  Distance             : {distance:.0f} miles (route unknown, using default)")

    # -- Build input vector ----------------------------------------------------
    input_vec, origin_info, dest_info = build_input_vector(
        month, day, crs_time, carrier, origin, dest, distance,
        origin_weather, dest_weather,
        carrier_dict, airport_lookup, exclude_attrs
    )

    # -- Verify neuron count matches model -------------------------------------
    assert len(input_vec) == net['nx'], (
        f"[ERROR] Input vector length {len(input_vec)} != model expects {net['nx']}"
    )

    # -- Forward pass ----------------------------------------------------------
    forward(net, input_vec)
    prob_delayed = net['y'][1]   # y[1] = delayed probability

    # -- Display results -------------------------------------------------------
    print()
    print("+--------------------------------------------------+")
    print("|                FLIGHT SUMMARY                   |")
    print("+--------------------------------------------------+")
    print(f"|  Route    : {origin} -> {dest:<35} |")
    print(f"|  Date     : {DAY_NAMES[str(day)]}, month {month:<30} |")
    print(f"|  Departs  : {crs_time:04d}  ({crs_time//100:02d}:{crs_time%100:02d})                       |")
    print(f"|  Carrier  : {carrier:<38} |")
    print(f"|  Distance : {distance:.0f} miles (auto){'':<24} |")
    print("+--------------------------------------------------+")
    print(f"|  Origin hub         : {'Yes' if origin_info['is_hub'] else 'No':<29} |")
    print(f"|  Origin weather risk: {origin_weather}/3 (entered){'':<20} |")
    print(f"|  Dest hub           : {'Yes' if dest_info['is_hub'] else 'No':<29} |")
    print(f"|  Dest weather risk  : {dest_weather}/3 (entered){'':<22} |")
    print("+--------------------------------------------------+")

    bar_len = 30
    filled  = round(prob_delayed * bar_len)
    bar     = "#" * filled + "-" * (bar_len - filled)
    verdict = ">>> LIKELY DELAYED <<<" if prob_delayed >= 0.5 else ">>> LIKELY ON TIME <<<"

    print(f"|  Delay probability : {prob_delayed*100:5.1f}%                    |")
    print(f"|  [{bar}]          |")
    print(f"|                                                  |")
    print(f"|  {verdict:<48} |")
    print("+--------------------------------------------------+")
    print()


if __name__ == "__main__":
    main()