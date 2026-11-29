"""Generates data/sales_data.csv (1,200 synthetic retail transactions, seed=42).
36 records are deliberately corrupted (missing / invalid values) so that the
data-quality checks in sales_analysis.py have something to find."""
import csv, random, datetime

random.seed(42)
products = {  # name: (category, base price in INR)
    'Laptop': ('Electronics', 55000), 'Smartphone': ('Electronics', 22000), 'Headphones': ('Electronics', 2500),
    'Smart Watch': ('Electronics', 6500), 'Bluetooth Speaker': ('Electronics', 3200), 'LED TV': ('Electronics', 38000),
    'Office Chair': ('Furniture', 7500), 'Study Table': ('Furniture', 9000), 'Bookshelf': ('Furniture', 5500),
    'T-Shirt': ('Clothing', 600), 'Jeans': ('Clothing', 1800), 'Jacket': ('Clothing', 3500),
    'Running Shoes': ('Footwear', 4200), 'Sandals': ('Footwear', 900), 'Rice 5kg': ('Grocery', 450),
    'Cooking Oil 1L': ('Grocery', 180), 'Tea 500g': ('Grocery', 260), 'Mixer Grinder': ('Home Appliances', 3800),
    'Microwave Oven': ('Home Appliances', 11000), 'Water Purifier': ('Home Appliances', 14500)}
locs = ['Delhi', 'Mumbai', 'Bengaluru', 'Chennai', 'Kolkata', 'Hyderabad', 'Faridabad', 'Pune']
qty_range = {'Electronics': (1, 4), 'Furniture': (1, 3), 'Clothing': (1, 8), 'Footwear': (1, 5),
             'Grocery': (1, 20), 'Home Appliances': (1, 3)}
start = datetime.date(2026, 1, 1)
rows = []
for i in range(1, 1201):
    p = random.choice(list(products)); cat, base = products[p]
    q = random.randint(*qty_range[cat]); price = round(base * random.uniform(0.9, 1.1), 2)
    d = (start + datetime.timedelta(days=random.randint(0, 303))).isoformat()
    rows.append([f'T{i:05d}', p, cat, random.choice(locs), q, price, d])

for k, idx in enumerate(random.sample(range(1200), 36)):   # inject dirty records
    r = rows[idx]; t = k % 6
    if t == 0: r[1] = ''                          # missing product name
    elif t == 1: r[4] = ''                        # missing quantity
    elif t == 2: r[4] = -random.randint(1, 3)     # negative quantity
    elif t == 3: r[5] = ''                        # missing unit price
    elif t == 4: r[6] = '2026-13-45'              # invalid date
    else: r[3] = ''                               # missing store location

with open('data/sales_data.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['TransactionID', 'ProductName', 'Category', 'StoreLocation',
                'QuantitySold', 'UnitPrice', 'TransactionDate'])
    w.writerows(rows)
print('wrote data/sales_data.csv with', len(rows), 'rows')
