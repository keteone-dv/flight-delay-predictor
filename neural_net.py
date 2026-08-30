import random
import math

# Global variables
alpha = 0.01
USE_NORMALIZATION = True
EXCLUDE_ATTRS = []

# Dictionary for one-hot encoding (carrier only)
carrier_dict = {}


# ---------------- Neural Network Core Functions ----------------
def make(nx, nz, ny):
    """Creates the neural network structure by initializing the weight matrices. 
    It generates random weights for the hidden and output layers. 
    This ensures the network starts learning from a non-zero state."""
    nn = {
        'nx': nx, 'nz': nz, 'ny': ny,
        'x': [], 'z': [], 'y': [],
        'wzx': [], 'wyz': [],
        'dz': [], 'dy': []
    }
    nn['wzx'] = [[random.uniform(-0.5, 0.5) for _ in range(nx + 1)] for _ in range(nz)]
    nn['wyz'] = [[random.uniform(-0.5, 0.5) for _ in range(nz + 1)] for _ in range(ny)]
    return nn

def sigmoid(x):
    """Acts as the activation function for the neurons. 
    It maps any input value to a probability between 0 and 1. 
    This helps the network make clear, non-linear decisions for binary outcomes."""
    return 1.0 / (1.0 + math.exp(-x))

def forward(nn, input_vector):
    """Propagates input data through the layers to calculate a prediction. 
    It multiplies inputs by weights and applies the sigmoid function at each stage. 
    This defines how the network "thinks" about the current input."""
    nn['x'] = input_vector + [-1]
    nn['z'] = []
    for i in range(nn['nz']):
        sum_val = sum(nn['x'][j] * nn['wzx'][i][j] for j in range(nn['nx'] + 1))
        nn['z'].append(sigmoid(sum_val))
    nn['z'].append(-1)
    nn['y'] = []
    for i in range(nn['ny']):
        sum_val = sum(nn['z'][j] * nn['wyz'][i][j] for j in range(nn['nz'] + 1))
        nn['y'].append(sigmoid(sum_val))

def backward(nn, target_vector):
    """Implements the backpropagation algorithm to learn from errors. 
    It calculates the difference between predicted and actual results, 
    then adjusts weights accordingly. This is where the model "improves" itself."""
    nn['dy'] = []
    for i in range(nn['ny']):
        y = nn['y'][i]
        t = target_vector[i]
        nn['dy'].append(y * (1 - y) * (t - y))

    nn['dz'] = []
    for j in range(nn['nz']):
        z = nn['z'][j]
        error_sum = sum(nn['wyz'][i][j] * nn['dy'][i] for i in range(nn['ny']))
        nn['dz'].append(z * (1 - z) * error_sum)

    for i in range(nn['ny']):
        for j in range(nn['nz'] + 1):
            nn['wyz'][i][j] += alpha * nn['z'][j] * nn['dy'][i]

    for i in range(nn['nz']):
        for j in range(nn['nx'] + 1):
            nn['wzx'][i][j] += alpha * nn['x'][j] * nn['dz'][i]

def iterate(nn, input_vector, target_vector):
    """Orchestrates the full learning cycle for a single record. 
    It triggers the forward pass to predict and then the backward pass to optimize. 
    This is the primary unit of the training process."""
    forward(nn, input_vector)
    backward(nn, target_vector)


# ---------------- Encoding Helpers ----------------
def one_hot_encode(value, dictionary):
    """Transforms categorical labels, like airline carriers, 
    into a binary vector format. Since neural networks only process numbers, 
    this conversion allows the model to interpret discrete categories effectively."""
    vec = [0] * len(dictionary)
    if value in dictionary:
        vec[dictionary[value]] = 1
    return vec

def build_dictionaries(file_path):
    """
    Build carrier one-hot dictionary, airport lookup table, and route
    distance lookup from CSV.
    Origin and Dest are NO LONGER one-hot encoded.
    Returns: (carrier_dict, airport_lookup, route_distances)
    """
    carrier_dict    = {}
    airport_lookup  = {}
    route_distances = {}
    route_counts    = {}

    with open(file_path, 'r') as f:
        lines = f.readlines()[1:]  # skip header

    for line in lines:
        v = line.strip().split(',')
        if len(v) < 16:
            continue

        carrier  = v[3]
        origin   = v[4]
        dest     = v[8]
        distance = float(v[12])

        # Carrier dictionary (one-hot encoding retained)
        if carrier not in carrier_dict:
            carrier_dict[carrier] = len(carrier_dict)

        # Airport enrichment lookup from Origin columns
        if origin not in airport_lookup:
            airport_lookup[origin] = {
                'log_traffic':  float(v[5]),
                'is_hub':       int(v[6]),
                'is_europe':    int(v[7])
            }
        # Airport enrichment lookup from Dest columns
        if dest not in airport_lookup:
            airport_lookup[dest] = {
                'log_traffic':  float(v[9]),
                'is_hub':       int(v[10]),
                'is_europe':    int(v[11])
            }

        # Route distance accumulation for averaging
        key = f"{origin}-{dest}"
        route_distances[key] = route_distances.get(key, 0.0) + distance
        route_counts[key]    = route_counts.get(key, 0) + 1

    # Average out distances per route
    for key in route_distances:
        route_distances[key] = round(route_distances[key] / route_counts[key], 1)

    return carrier_dict, airport_lookup, route_distances


def translate(record, carrier_dict, airport_lookup,
              origin_weather, dest_weather,
              use_normalization=True, exclude_attrs=None):
    """
    Convert a CSV record (list of strings) into [input_vector, true_class, target_vector].
    Origin and Dest strings are used only for airport_lookup ? NOT one-hot encoded.
    Weather risks are passed in explicitly (not looked up from airport_lookup).

    CSV column layout:
      0  Month
      1  DayOfWeek
      2  CRSDepTime
      3  UniqueCarrier
      4  Origin
      5  Origin_Log_Traffic
      6  Origin_IsHub
      7  Origin_IsEurope
      8  Dest
      9  Dest_Log_Traffic
      10 Dest_IsHub
      11 Dest_IsEurope
      12 Distance
      13 Origin_Weather_Risk  (read here for training; passed in for prediction)
      14 Dest_Weather_Risk    (read here for training; passed in for prediction)
      15 Delayed
    """
    if exclude_attrs is None:
        exclude_attrs = []

    month    = int(record[0])
    day      = int(record[1])
    crs_time = int(record[2])
    carrier  = record[3]
    origin   = record[4]
    dest     = record[8]
    distance = float(record[12])
    delayed  = int(record[15])

    # Airport enrichment (log_traffic, is_hub, is_europe only ? no weather)
    origin_info = airport_lookup.get(origin, {'log_traffic': 4.0, 'is_hub': 0, 'is_europe': 0})
    dest_info   = airport_lookup.get(dest,   {'log_traffic': 4.0, 'is_hub': 0, 'is_europe': 0})

    # Time conversion: HHMM -> minutes
    hours       = crs_time // 100
    minutes     = crs_time % 100
    crs_minutes = hours * 60 + minutes

    # Min-Max normalization ? all features strictly bounded [0.0, 1.0]
    month_norm          = month / 12.0
    day_norm            = day / 7.0
    time_norm           = crs_minutes / (24.0 * 60.0)
    distance_norm       = distance / 3000.0
    origin_log_norm     = origin_info['log_traffic'] / 5.0
    dest_log_norm       = dest_info['log_traffic']   / 5.0
    origin_weather_norm = origin_weather / 3.0        # Rule 2: divide by 3.0
    dest_weather_norm   = dest_weather   / 3.0        # Rule 2: divide by 3.0

    # UniqueCarrier one-hot (retained per Rule 1)
    carrier_vec = one_hot_encode(carrier, carrier_dict)

    # Build input vector (no Origin or Dest one-hot)
    input_vector = []

    if 'Month'               not in exclude_attrs: input_vector.append(month_norm)
    if 'DayOfWeek'           not in exclude_attrs: input_vector.append(day_norm)
    if 'CRSDepTime'          not in exclude_attrs: input_vector.append(time_norm)
    if 'Distance'            not in exclude_attrs: input_vector.append(distance_norm)
    if 'Origin_Log_Traffic'  not in exclude_attrs: input_vector.append(origin_log_norm)
    if 'Origin_IsHub'        not in exclude_attrs: input_vector.append(float(origin_info['is_hub']))
    if 'Origin_IsEurope'     not in exclude_attrs: input_vector.append(float(origin_info['is_europe']))
    if 'Dest_Log_Traffic'    not in exclude_attrs: input_vector.append(dest_log_norm)
    if 'Dest_IsHub'          not in exclude_attrs: input_vector.append(float(dest_info['is_hub']))
    if 'Dest_IsEurope'       not in exclude_attrs: input_vector.append(float(dest_info['is_europe']))
    if 'Origin_Weather_Risk' not in exclude_attrs: input_vector.append(origin_weather_norm)
    if 'Dest_Weather_Risk'   not in exclude_attrs: input_vector.append(dest_weather_norm)
    if 'UniqueCarrier'       not in exclude_attrs: input_vector.extend(carrier_vec)

    target_vector = [1, 0] if delayed == 0 else [0, 1]
    return [input_vector, delayed, target_vector]


def compute_input_size(carrier_dict, exclude_attrs=None):
    """
    Calculate the number of input neurons.
    Origin and Dest one-hot removed. Result with no exclusions: 22 neurons.
      - 4 numeric scalars  : Month, DayOfWeek, CRSDepTime, Distance
      - 6 airport enrichment: Origin_Log_Traffic, Origin_IsHub, Origin_IsEurope,
                               Dest_Log_Traffic,   Dest_IsHub,   Dest_IsEurope
      - 2 weather risks    : Origin_Weather_Risk, Dest_Weather_Risk
      - 10 carrier one-hot : UniqueCarrier (10 carriers in dataset)
      TOTAL = 22
    """
    if exclude_attrs is None:
        exclude_attrs = []
    size = 0
    if 'Month'               not in exclude_attrs: size += 1
    if 'DayOfWeek'           not in exclude_attrs: size += 1
    if 'CRSDepTime'          not in exclude_attrs: size += 1
    if 'Distance'            not in exclude_attrs: size += 1
    if 'Origin_Log_Traffic'  not in exclude_attrs: size += 1
    if 'Origin_IsHub'        not in exclude_attrs: size += 1
    if 'Origin_IsEurope'     not in exclude_attrs: size += 1
    if 'Dest_Log_Traffic'    not in exclude_attrs: size += 1
    if 'Dest_IsHub'          not in exclude_attrs: size += 1
    if 'Dest_IsEurope'       not in exclude_attrs: size += 1
    if 'Origin_Weather_Risk' not in exclude_attrs: size += 1
    if 'Dest_Weather_Risk'   not in exclude_attrs: size += 1
    if 'UniqueCarrier'       not in exclude_attrs: size += len(carrier_dict)
    return size
