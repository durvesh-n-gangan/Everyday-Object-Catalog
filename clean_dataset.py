"""Clean Dataset.xlsx into the Milestone-1 labels.csv schema.

Decisions (agreed 2026-07-12):
  - class labels canonicalized to the spec's shared pool with domain prefixes;
    off-pool classes kept with off_pool=True; judgment merges get needs_review=True
  - bare 'bottle'/'brush'/'pill'/'footwear' and mixed classes resolved by visual
    inspection of the images (see audit_report.md)
  - missing captions/instance_ids synthesized and marked via *_source columns
  - off-schema attribute keys parked in extra_attributes
Outputs: Dataset_clean.xlsx, class_mapping.csv, attributes.yaml, audit_report.md
The original Dataset.xlsx is never modified.
"""
import hashlib
import os
import random
import re
from collections import Counter, defaultdict

import pandas as pd

WORK = os.path.dirname(os.path.abspath(__file__))
df = pd.read_excel(os.path.join(WORK, 'Dataset.xlsx'))
n_input = len(df)

# ---------------------------------------------------------------- paths
df['image_path'] = df['image_path'].astype(str).str.replace('\\', '/', regex=False).str.strip()
missing_files = [p for p in df['image_path']
                 if not os.path.exists(os.path.join(WORK, p))
                 and not os.path.exists(os.path.join(WORK, 'duplicates_removed', os.path.basename(p)))]
assert not missing_files, f'paths missing on disk: {missing_files[:5]}'

# ------------------------------------------------- duplicate-content removal
# byte-identical files violate the spec's no-duplicates rule and can leak
# content across splits; keep one referenced copy per group, quarantine the rest
DUP_DIR = os.path.join(WORK, 'duplicates_removed')
os.makedirs(DUP_DIR, exist_ok=True)
img_dir = os.path.join(WORK, 'images')
hashes = defaultdict(list)
for fn in sorted(os.listdir(img_dir)):
    fp = os.path.join(img_dir, fn)
    if os.path.isfile(fp):
        hashes[hashlib.md5(open(fp, 'rb').read()).hexdigest()].append(fn)
referenced = set(df['image_path'].str.replace('images/', '', regex=False))
dup_log = []
for h in sorted(hashes):
    fs = hashes[h]
    if len(fs) < 2:
        continue
    ref_fs = sorted(f for f in fs if f in referenced)
    keeper = ref_fs[0] if ref_fs else sorted(fs)[0]
    for f in fs:
        if f != keeper:
            os.rename(os.path.join(img_dir, f), os.path.join(DUP_DIR, f))
            dup_log.append({'removed': f, 'kept': keeper, 'was_referenced': f in referenced})
if dup_log:
    pd.DataFrame(dup_log).to_csv(os.path.join(WORK, 'duplicates_removed.csv'), index=False)
# drop rows whose file was quarantined (this run or a previous one)
gone = ~df['image_path'].map(lambda p: os.path.exists(os.path.join(WORK, p)))
n_dropped = int(gone.sum())
df = df[~gone].reset_index(drop=True)

# ------------------------------------------------- merge stray 6th column
u5 = df['Unnamed: 5']
iid_source = pd.Series('original', index=df.index)
iid_source[df['instance_id'].isna()] = ''
from_u5 = df['instance_id'].isna() & u5.notna()
df.loc[from_u5, 'instance_id'] = u5[from_u5]
iid_source[from_u5] = 'column6'
df = df.drop(columns=['Unnamed: 5'])

# ---------------------------------------------------------------- classes
df['raw_class_label'] = df['class_label'].astype(str).str.strip()

# raw -> (canonical, off_pool, needs_review)
M = {}
def add(canon, raws, off_pool=False, review=False):
    for r in raws:
        M[r] = (canon, off_pool, review)

# Stationery
add('stationery_pen', ['pen', 'stationery_pen', 'stationary_pen', 'Stationery_Pen'])
add('stationery_pencil', ['pencil', 'stationary_pencil'])
add('stationery_notebook', ['notebook', 'stationary_notebook', 'stationery_notebook', 'Stationery_notebook'])
add('stationery_sharpener', ['sharpener', 'stationary_sharpener'])
add('stationery_calculator', ['calculator', 'stationery_calculator', 'stationary_calculator'])
add('stationery_scissors', ['scissor', 'stationary_scissors'])
add('stationery_tape_dispenser', ['stationary_tape_dispenser'])
add('stationery_stapler', ['stationary_stapler'])
add('stationery_binder_clip', ['stationary_binder_clip'])
add('stationery_eraser', ['stationary_eraser'])
add('stationery_ruler', ['stationary_ruler'])
add('stationery_marker', ['stationary_marker'])
# Electronics_Accessories (spec example shortens to electronics_)
add('electronics_mouse', ['mouse', 'electronics_mouse', 'electronics_accessories_mouse', 'Electronics_Accessories_mouse'])
add('electronics_keyboard', ['keyboard', 'electronics_keyboard'])
add('electronics_earphones', ['earphones', 'electronic_accessories_earphones', 'electronics_earphones'])
add('electronics_phone_charger', ['phone_charger', 'electronic_accessories_phone_charger', 'electronics_phone_charger'])
add('electronics_usb_cable', ['usb_cable', 'electronics_usb_cable'])
add('electronics_power_bank', ['power_banks', 'electronics_power_bank'])
add('electronics_sd_card', ['electronics_sd_card'])
add('electronics_usb_hub', ['electronics_usb_hub'])
add('electronics_headphones', ['electronics_headphones'], off_pool=True)
add('electronics_speaker', ['electronics_speaker'], off_pool=True)
add('electronics_monitor', ['electronics_monitor'], off_pool=True)
add('electronics_laptop', ['electronics_laptop'], off_pool=True)
# Tableware
add('tableware_mug', ['mug', 'tableware_mug', 'food_storage_mug'])
add('tableware_cup', ['cup', 'Cup', 'tableware_cup'])
add('tableware_plate', ['plate'])
add('tableware_tumbler', ['bathroom_tumbler'], review=True)  # bathroom tumbler -> pool tumbler
add('tableware_water_bottle', ['water_bottle', 'tableware_water_bottle', 'Tableware_Water_Bottle',
                               'food_storage_water_bottle', 'bottle']  # 'bottle': visually verified water bottles (teams 15/16/24)
    + [f'water_bottle_{i}' for i in range(1, 12)])  # team23: instance number baked into class
# Personal_Care
add('personal_care_toothpaste', ['toothpaste', 'bathroom_toothpaste'])
add('personal_care_toothbrush', ['toothbrush', 'personal_care_toothbrush', 'bathroom_toothbrush'])
add('personal_care_comb', ['comb', 'personal_care_comb', 'bathroom_comb'])
add('personal_care_soap_bar', ['personal_care_soap_bar'])
add('personal_care_shampoo_bottle', ['shampoo_bottle', 'Shampoo_bottle', 'personal_care_shampoo_bottle',
                                     'Personal_Care_shampoo_bottle', 'bathroom_shampoo_bottle',
                                     'shampoo'])  # 'shampoo': visually verified bottles
add('personal_care_lotion_bottle', ['lotion_bottle'])
add('personal_care_razor', ['bathroom_razor'])
# Clothing
add('clothing_wrist_watch', ['clothing_wrist_watch', 'wrist_watch', 'wristwatch', 'watch', 'clothing_watch'])
add('clothing_wallet', ['wallet', 'Clothing_wallet', 'clothing_wallet'])
add('clothing_cap', ['cap', 'clothing_cap'])
add('clothing_belt', ['clothing_belt'])
add('clothing_sunglasses', ['clothing_sunglasses'])
add('clothing_spectacles', ['clothing_spectacles'], off_pool=True)
add('clothing_socks', ['clothing_socks'], off_pool=True)
add('clothing_handkerchief', ['clothing_handkerchief'], off_pool=True)
add('clothing_tshirt', ['clothing_tshirt'], off_pool=True)
add('clothing_shorts', ['clothing_shorts'], off_pool=True)
add('clothing_trousers', ['clothing_trousers'], off_pool=True)
# Footwear
add('footwear_sneakers', ['sneakers', 'sneaker', 'footwear_sneakers', 'Footwear_Sneakers'])
add('footwear_slippers', ['slippers', 'footware_slippers', 'footwear_slippers', 'clothing_slippers'])
add('footwear_flip_flops', ['flip_flops'])
# Travel
add('travel_backpack', ['backpack', 'travel_backpack', 'Travel_backpack', 'Travel_bagpack'])
add('travel_suitcase', ['travel_suitcase', 'suitcase'])
add('travel_handbag', ['travel_handbag'])
add('travel_umbrella', ['umbrella'])
# Food_Storage / Kitchen
add('food_storage_lunchbox', ['lunchbox'])
add('food_storage_plastic_container', ['plastic_container', 'storage_plastic_container', 'food_storage_plastic_container'])
add('food_storage_glass_jar', ['food_storage_jars'], review=True)
add('kitchen_rolling_pin', ['food_storage_rolling_pin'])
add('kitchen_whisk', ['food_storage_whisk'])
add('food_storage_spoon', ['food_storage_spoon'], off_pool=True)
add('food_storage_knife', ['food_storage_knife'], off_pool=True)
add('food_storage_fork', ['food_storage_fork'], off_pool=True)
add('food_storage_dishes', ['food_storage_dishes'], off_pool=True)
add('food_storage_pressure_cooker', ['food_storage_pressure_cooker'], off_pool=True)
add('food_storage_pan', ['food_storage_pan'], off_pool=True)
# Sports
add('sports_shuttlecock', ['sports_shuttlecock', 'sports_shuttle_cock'])
add('sports_tennis_ball', ['tennisball', 'sports_tennis_ball'])
for c in ['sports_bat', 'sports_wickets', 'sports_badminton_racket', 'sports_basketball', 'sports_football',
          'sports_rugby', 'sports_tt_racket', 'sports_dumbbell', 'sports_baseball_bat', 'sports_chessboard']:
    add(c, [c], off_pool=True)
# Medical
add('medical_pill_strip', ['pill_strip', 'Medical_pill_strip', 'medical_pill_strip',
                           'pill'])  # 'pill': visually verified blister strips
add('medical_ointment_tube', ['medical_ointment_tube'])
add('medical_bandage_roll', ['medical_bandage_roll'])
add('medical_cotton_swabs', ['medical_cotton_swabs'])
for c in ['medical_patient_monitor', 'medical_medical_bottle', 'medical_injections', 'medical_ambulance',
          'medical_wheelchair', 'medical_stethoscope', 'medical_scalpel', 'medical_bp_tool', 'medical_band_aid']:
    add(c, [c], off_pool=True)
# Others
add('cosmetics_lipstick', ['Cosmetics_lipstick'])
add('arts_paintbrush', ['paintbrush', 'brush'])  # 'brush': visually verified paintbrushes
add('home_storage_hanger', ['hanger'])
add('home_storage_clothespin', ['homestorage_clothespin'])
add('small_appliances_electric_kettle', ['electric_kettle', 'small_appliances_electric_kettle',
                                         'food_storage_kettle'])  # kettles verified electric
add('tools_screwdriver', ['screwdriver', 'Tools_screwdriver'])
# Bathroom / Furniture off-pool
for c in ['bathroom_handwashing', 'bathroom_bucket', 'bathroom_tap', 'bathroom_tongue_cleaner',
          'bathroom_soapbox', 'bathroom_loofah', 'furniture_dustbin', 'furniture_cupboard', 'furniture_shelf',
          'furniture_chair', 'furniture_door', 'furniture_bed', 'furniture_ac', 'furniture_tubelight',
          'furniture_table', 'furniture_switchboard', 'furniture_window', 'furniture_fan']:
    add(c, [c], off_pool=True)
# Per-row resolved classes get a placeholder; actual value assigned below
for r in ['footwear', 'Earpods_headphones', 'footwear_shoes', 'clothing_shoes', 'personal_care_deodorant']:
    M[r] = (None, None, None)

unmapped = set(df['raw_class_label']) - set(M)
assert not unmapped, f'unmapped classes: {sorted(unmapped)}'

def filenum(path):
    m = re.search(r'(\d+)\.\w+$', path)
    return int(m.group(1)) if m else None

def map_row(row):
    raw, path = row['raw_class_label'], row['image_path']
    canon, off, rev = M[raw]
    if canon is not None:
        return pd.Series([canon, off, rev])
    n = filenum(path)
    if raw == 'footwear':  # Team15, visual per-block assignment (blocks of 5)
        sandals = set(range(1, 6)) | set(range(36, 41)) | set(range(46, 51))
        slippers = set(range(11, 16)) | set(range(26, 31)) | set(range(56, 61))
        c = 'footwear_sandals' if n in sandals else 'footwear_slippers' if n in slippers else 'footwear_flip_flops'
        return pd.Series([c, False, False])
    if raw == 'Earpods_headphones':  # Team17, instance _N_ inspected: 0,4,10,11 are over-ear
        m = re.search(r'_(\d+)_\d+\.\w+$', path)
        inst = int(m.group(1))
        if inst in (0, 4, 10, 11):
            return pd.Series(['electronics_headphones', True, False])
        return pd.Series(['electronics_earphones', False, False])
    if raw == 'clothing_shoes':  # Team12, per-file inspection: 3 formal
        formal = {6, 9, 10}
        if n in formal:
            return pd.Series(['footwear_shoes', True, False])
        return pd.Series(['footwear_sneakers', False, False])
    if raw == 'footwear_shoes':  # team8, sampled: blocks 046-055 formal
        if n is not None and 46 <= n <= 55:
            return pd.Series(['footwear_shoes', True, True])
        return pd.Series(['footwear_sneakers', False, False])
    if raw == 'personal_care_deodorant':  # team13, sampled: block 036-040 roll-on, rest spray
        if n is not None and 36 <= n <= 40:
            return pd.Series(['personal_care_deodorant_stick', False, True])
        return pd.Series(['personal_care_deodorant_spray', True, False])
    raise ValueError(raw)

df[['class_label', 'off_pool', 'needs_review']] = df.apply(map_row, axis=1)

# individual rows flagged by the 60-image visual audit (object does not match its class)
VISUAL_FLAGS = ['images/Team15_bottle_42.jpg',      # squat lidded pot, not a bottle
                'images/team3_comb_020.jpg',        # hairbrush labeled comb
                'images/team14_slippers (61).jpg']  # thong flip-flop labeled slippers
df.loc[df['image_path'].isin(VISUAL_FLAGS), 'needs_review'] = True

# ---------------------------------------------------------------- attributes
KEY_MAP = {'colour': 'color', 'conidition': 'condition', 'matrial': 'material'}
SCHEMA_KEYS = ['color', 'material', 'condition', 'size']
VALUE_MAP = {
    'biege': 'beige', 'grey': 'gray', 'golden': 'gold', 'clear': 'transparent',
    'multi-color': 'multicolor', 'multi-colored': 'multicolor', 'multi_color': 'multicolor',
    'multi-colour': 'multicolor', 'multi_colour': 'multicolor',
    'platic': 'plastic', 'wooden': 'wood', 'nan': 'unknown', 'none': 'unknown',
}
COLOR_WORDS = {'black', 'white', 'blue', 'red', 'green', 'silver', 'gray', 'pink', 'yellow',
               'purple', 'orange', 'brown', 'gold', 'beige', 'maroon', 'teal', 'multicolor'}

def norm_value(v):
    v = v.strip().strip('"').strip().lower().replace(' ', '_')
    v = VALUE_MAP.get(v, v)
    if '+' in v or '_and_' in v:  # compound values: one separator, sorted components
        parts = sorted(VALUE_MAP.get(p, p) for p in re.split(r'\+|_and_', v) if p)
        v = '_and_'.join(parts)
    return v or 'unknown'

def clean_attributes(a):
    core, extra = {}, []
    for kv in re.split(r'[;,]', str(a)):
        kv = kv.strip().strip('"').strip()
        if not kv:
            continue
        if ':' in kv:
            k, v = kv.split(':', 1)
            k = k.strip().strip('"').strip().lower()
            k = KEY_MAP.get(k, k)
            v = norm_value(v)
            if k in SCHEMA_KEYS:
                core.setdefault(k, v)  # first value wins; dupes go to extra
                if core[k] != v:
                    extra.append(f'{k}:{v}')
            else:
                extra.append(f'{k}:{v}')
        else:
            v = kv.lower().replace(' ', '_')
            if v != 'unknown':  # bare 'unknown' tokens carry no information
                extra.append(v)
    if core.get('material') in COLOR_WORDS:  # a color mistakenly annotated as material
        core.setdefault('color', core['material'])
        core['material'] = 'unknown'
    for k in SCHEMA_KEYS:  # spec: every attribute present, unknown as fallback
        core.setdefault(k, 'unknown')
    attrs = ';'.join(f'{k}:{core[k]}' for k in SCHEMA_KEYS)
    return pd.Series([attrs, ';'.join(extra)])

df[['attributes', 'extra_attributes']] = df['attributes'].apply(clean_attributes)

# ---------------------------------------------------------------- instance_id
# Discovery: the original instance_id column (and the stray 6th column) hold
# PER-IMAGE ids — 7538 non-null values, 7538 unique. The spec requires a stable
# id per PHYSICAL OBJECT (its 5 shots share one id), so we keep the originals
# as original_image_id and derive object-level groups from the shot patterns.
df['original_image_id'] = df['instance_id']
id_counts = df['instance_id'].value_counts()

def team_of(path):
    m = re.search(r'/((?i:team)[_ ]?\d+)', path)
    return m.group(1).replace(' ', '_') if m else 'unknown_team'

def derive_instance(row):
    path, raw, oid = row['image_path'], row['raw_class_label'], row['original_image_id']
    stem = re.sub(r'\.\w+$', '', os.path.basename(path))
    # an original id shared by several rows is a real object group — keep it
    if pd.notna(oid) and id_counts.get(oid, 0) > 1:
        return str(oid).strip(), 'original_grouped'
    if raw.startswith('water_bottle_'):          # team23: instance was in the class name
        return f'Team23_water_bottle_{raw.rsplit("_", 1)[1]}', 'derived_from_class'
    m = re.match(r'(.+)_(\d+)_(\d+)$', stem)     # Team17 pattern <object>_<instance>_<shot>
    if m and team_of(path).lower() == 'team17':
        return f'{m.group(1)}_{m.group(2)}', 'derived_pattern_filename'
    m = re.match(r'(.+)_([a-z])$', stem)         # trailing shot letter, e.g. team9_cup_10_c
    if m:
        return m.group(1), 'derived_pattern_filename'
    # original id with a trailing shot letter, e.g. Team14_BlackWatch_A/_B/_C
    if pd.notna(oid):
        m = re.match(r'(.*[A-Za-z].*)_([A-Za-z])$', str(oid).strip())
        if m:
            return m.group(1), 'derived_pattern_id'
    n = filenum(path)                            # sequential counters: blocks of 5 = one object
    if n is not None:                            # (block structure visually confirmed for teams 8/13/15)
        block = (n - 1) // 5 + 1
        return f'{team_of(path)}_{row["class_label"]}_blk{block}', 'derived_block5'
    return stem, 'derived_unique'

derived = [derive_instance(row) for _, row in df.iterrows()]
df['instance_id'] = [d[0] for d in derived]
df['instance_id_source'] = [d[1] for d in derived]

# instance ids must not straddle classes (would corrupt the split); suffix collisions
by_iid = df.groupby('instance_id')['class_label'].nunique()
collisions = set(by_iid[by_iid > 1].index)
mask = df['instance_id'].isin(collisions)
df.loc[mask, 'instance_id'] = df.loc[mask, 'instance_id'] + '__' + df.loc[mask, 'class_label']

# uniform spec-style naming: Team<N>_<class>_<seq>, sequenced per team+class in
# file order; renames only — the grouping of photos into objects is unchanged
team_num = df['image_path'].str.extract(r'(?i)team[_ ]?(\d+)')[0].fillna('0')
spans = df.assign(t=team_num).groupby('instance_id')['t'].nunique()
assert (spans == 1).all(), 'an instance group spans two teams'
rename = {}
for (t, cls), grp in df.assign(t=team_num).groupby(['t', 'class_label']):
    order = grp.groupby('instance_id')['image_path'].min().sort_values()
    for i, iid in enumerate(order.index, 1):
        rename[iid] = f'Team{t}_{cls}_{i:02d}'
df['instance_id'] = df['instance_id'].map(rename)

# ---------------------------------------------------------------- captions
def object_name(canon):
    for pre in ['small_appliances_', 'home_storage_', 'food_storage_', 'personal_care_', 'electronics_',
                'stationery_', 'tableware_', 'clothing_', 'footwear_', 'travel_', 'kitchen_', 'sports_',
                'medical_', 'cosmetics_', 'arts_', 'tools_', 'bathroom_', 'furniture_', 'cleaning_']:
        if canon.startswith(pre):
            return canon[len(pre):].replace('_', ' ')
    return canon.replace('_', ' ')

def synth_caption(row):
    attrs = dict(kv.split(':') for kv in row['attributes'].split(';') if kv)
    words = [attrs[k] for k in ('condition', 'size', 'color', 'material') if attrs.get(k, 'unknown') != 'unknown']
    words.append(object_name(row['class_label']))
    cap = ' '.join(words).replace('_', ' ')
    if len(cap.split()) < 5:
        cap += ' on a plain background'
    return cap

df['caption_source'] = 'original'
nocap = df['caption'].isna() | (df['caption'].astype(str).str.strip() == '')
df.loc[nocap, 'caption'] = df[nocap].apply(synth_caption, axis=1)
df.loc[nocap, 'caption_source'] = 'derived'
df['caption'] = df['caption'].astype(str).str.strip()

# ---------------------------------------------------------------- split (80/20, identity-disjoint)
rng = random.Random(42)
df['split'] = 'train'
single_instance_classes = []
for cls, grp in df.groupby('class_label'):
    instances = sorted(grp['instance_id'].unique())
    if len(instances) < 2:
        single_instance_classes.append(cls)
        continue
    rng.shuffle(instances)
    sizes = grp['instance_id'].value_counts()
    target = 0.20 * len(grp)
    val_ids, count = [], 0
    for iid in instances:  # add an instance only if it moves val closer to 20%
        if abs(count + sizes[iid] - target) < abs(count - target):
            val_ids.append(iid)
            count += sizes[iid]
    if len(val_ids) == len(instances):  # never put every instance in val
        val_ids = val_ids[:-1]
    if not val_ids:                     # nor leave val empty: use the smallest instance
        val_ids = [sizes.idxmin()]
    df.loc[grp.index[grp['instance_id'].isin(val_ids)], 'split'] = 'val'

leak = df.groupby('instance_id')['split'].nunique()
assert (leak == 1).all(), 'identity-disjoint violation'

# ---------------------------------------------------------------- outputs
cols = ['image_path', 'class_label', 'attributes', 'caption', 'split', 'instance_id',
        'extra_attributes', 'off_pool', 'needs_review', 'caption_source', 'instance_id_source',
        'original_image_id', 'raw_class_label']
out = df[cols].sort_values(['class_label', 'image_path']).reset_index(drop=True)
assert len(out) == n_input - n_dropped
out.to_excel(os.path.join(WORK, 'Dataset_clean.xlsx'), index=False)

VISUALLY_RESOLVED = {'bottle', 'brush', 'pill', 'footwear', 'Earpods_headphones', 'clothing_shoes',
                     'footwear_shoes', 'personal_care_deodorant', 'shampoo', 'food_storage_kettle',
                     'bathroom_tumbler'}
mapping = (df.groupby(['raw_class_label', 'class_label', 'off_pool', 'needs_review']).size()
             .reset_index(name='rows').sort_values('rows', ascending=False))
mapping['basis'] = ['visual_inspection' if r in VISUALLY_RESOLVED
                    else 'kept_off_pool' if o else 'name_normalization'
                    for r, o in zip(mapping['raw_class_label'], mapping['off_pool'])]
mapping.to_csv(os.path.join(WORK, 'class_mapping.csv'), index=False)

vocab = {k: Counter() for k in SCHEMA_KEYS}
for a in df['attributes']:
    for kv in a.split(';'):
        if kv:
            k, v = kv.split(':')
            vocab[k][v] += 1
with open(os.path.join(WORK, 'attributes.yaml'), 'w') as f:
    for k in SCHEMA_KEYS:
        vals = sorted(v for v in vocab[k] if v != 'unknown') + ['unknown']
        f.write(f'{k}: [{", ".join(vals)}]\n')

# duplicate-content scan over all files on disk
hashes = defaultdict(list)
img_dir = os.path.join(WORK, 'images')
for fn in os.listdir(img_dir):
    fp = os.path.join(img_dir, fn)
    if os.path.isfile(fp):
        hashes[hashlib.md5(open(fp, 'rb').read()).hexdigest()].append(fn)
dup_groups = {h: fs for h, fs in hashes.items() if len(fs) > 1}
referenced = set(df['image_path'].str.replace('images/', '', regex=False))
orphans = sorted(set(os.listdir(img_dir)) - referenced - {'.DS_Store'})

# ---------------------------------------------------------------- audit
cls_counts = df['class_label'].value_counts()
inst_per_class = df.groupby('class_label')['instance_id'].nunique()
img_per_inst = df.groupby('instance_id').size()
capw = df['caption'].str.split().str.len()
split_pct = df.groupby('class_label')['split'].apply(lambda s: (s == 'val').mean())
with open(os.path.join(WORK, 'audit_report.md'), 'w') as f:
    f.write('# Dataset_clean.xlsx audit\n\n')
    f.write(f'- rows: {len(df)} (input {n_input}; {n_dropped} rows dropped as duplicate-content images, '
            'their files quarantined in duplicates_removed/, see duplicates_removed.csv)\n')
    f.write(f'- classes: {df["class_label"].nunique()} (from {df["raw_class_label"].nunique()} raw labels)\n')
    f.write(f'- off-pool rows: {int(df["off_pool"].sum())} across {df[df["off_pool"]]["class_label"].nunique()} classes\n')
    f.write(f'- needs_review rows: {int(df["needs_review"].sum())}\n')
    f.write(f'- captions derived: {int((df["caption_source"]=="derived").sum())}; ')
    f.write(f'captions outside 5-12 words: {int(((capw < 5) | (capw > 12)).sum())} (original annotations, audit-only)\n')
    f.write('- NOTE: original instance_id/6th-column values were per-image (all unique), not per-object '
            'as the spec requires; they are preserved in original_image_id and object-level groups were '
            'derived from shot patterns for the identity-disjoint split\n')
    f.write('- NOTE: derived instance groups are approximate. Merging distinct objects into one group '
            '(observed, e.g. mixed-color block-of-5 groups) is leakage-safe; the residual risk is one '
            'object straddling a block boundary. Blocks-of-5 were visually confirmed for teams 8/13/15.\n')
    f.write('- NOTE: ambiguous raw labels (bottle, brush, pill, footwear, Earpods_headphones, '
            'clothing_shoes, footwear_shoes, personal_care_deodorant, shampoo, food_storage_kettle) were '
            'resolved by viewing sample images of every instance — see basis=visual_inspection in '
            'class_mapping.csv. One-to-many raw-to-canonical splits come from that inspection.\n')
    f.write('- NOTE: original captions were left untouched by agreement (only missing ones synthesized); '
            'the 5-12-word spec violations below are inherited from the source annotations.\n')
    f.write(f'- instance_id sources: {df["instance_id_source"].value_counts().to_dict()}\n')
    f.write(f'- split: {df["split"].value_counts().to_dict()}; identity-disjoint verified programmatically\n')
    f.write(f'- classes with val share outside 15-30%: {int(((split_pct < .15) | (split_pct > .30)).sum())}\n')
    f.write(f'- single-instance classes (all-train): {single_instance_classes}\n')
    f.write(f'- spec "<=5 images/instance" violations: {int((img_per_inst > 5).sum())} instances '
            f'(max {int(img_per_inst.max())})\n')
    f.write(f'- spec ">=12 instances/class" violations: {int((inst_per_class < 12).sum())} classes\n')
    f.write(f'- duplicate-content image groups on disk: {len(dup_groups)} '
            f'({sum(len(v) for v in dup_groups.values())} files)\n')
    f.write(f'- unreferenced files in images/: {len(orphans)}\n\n')
    f.write('## Class distribution (canonical)\n\n')
    for c, n in cls_counts.items():
        f.write(f'- {c}: {n} rows, {inst_per_class[c]} instances, val {split_pct[c]:.0%}'
                + (' **off-pool**' if df[df.class_label == c].off_pool.iloc[0] else '') + '\n')
    if dup_groups:
        f.write('\n## Duplicate-content groups (first 20)\n\n')
        for h, fs in list(dup_groups.items())[:20]:
            f.write(f'- {fs}\n')

print('rows', len(df), '| classes', df['class_label'].nunique(),
      '| off_pool', int(df['off_pool'].sum()), '| review', int(df['needs_review'].sum()),
      '| dup groups', len(dup_groups), '| val', int((df['split'] == 'val').sum()))
