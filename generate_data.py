import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import json # Import the json module

# --- Configuration for Data Generation ---
NUM_CUSTOMERS = 100
NUM_TRANSACTIONS = 5000 # More transactions to show patterns
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2025, 7, 15)

# --- Customer Profiles Data ---
customer_tiers = ['Gold', 'Platinum', 'Centurion']
customer_spending_profiles = {
    'Gold': {'dining': 0.3, 'travel': 0.1, 'retail': 0.4, 'groceries': 0.2, 'entertainment': 0.05, 'online_services': 0.05},
    'Platinum': {'dining': 0.2, 'travel': 0.4, 'retail': 0.2, 'groceries': 0.1, 'entertainment': 0.05, 'online_services': 0.05},
    'Centurion': {'dining': 0.25, 'travel': 0.35, 'retail': 0.2, 'groceries': 0.05, 'entertainment': 0.1, 'online_services': 0.05}
}
customer_locations = ['New York', 'Los Angeles', 'Chicago', 'Miami', 'San Francisco', 'London', 'Paris', 'Tokyo', 'Sydney']

customers_data = []
for i in range(NUM_CUSTOMERS):
    customer_id = f'CM{i+1:04d}'
    tier = random.choice(customer_tiers)
    location = random.choice(customer_locations)
    join_date = START_DATE + timedelta(days=random.randint(0, (END_DATE - START_DATE).days))
    
    # Simulate some recent travel for Platinum/Centurion
    recent_travel = None
    if tier in ['Platinum', 'Centurion'] and random.random() < 0.3: # 30% chance of recent travel
        travel_end_date = END_DATE - timedelta(days=random.randint(0, 30)) # Travel within last 30 days
        recent_travel = f"{random.choice(customer_locations)}-{travel_end_date.strftime('%Y-%m-%d')}"

    customers_data.append({
        'customer_id': customer_id,
        'tier': tier,
        'location': location,
        'join_date': join_date.strftime('%Y-%m-%d'),
        'spending_profile': customer_spending_profiles[tier], # Store as dict for later use
        'recent_travel': recent_travel
    })
customers_df = pd.DataFrame(customers_data)
# Convert spending_profile dict to JSON string for CSV storage using json.dumps
customers_df['spending_profile'] = customers_df['spending_profile'].apply(json.dumps)
customers_df.to_csv('customer_profiles.csv', index=False)
print(f"Generated {NUM_CUSTOMERS} customer profiles to customer_profiles.csv")

# --- Transaction Data ---
transaction_categories = ['Dining', 'Travel', 'Retail', 'Groceries', 'Entertainment', 'Online Services', 'Utilities', 'Healthcare']
merchants = {
    'Dining': ['FineDine Bistro', 'QuickBite Cafe', 'Sushi Spot', 'Pizza Palace'],
    'Travel': ['Global Airlines', 'Voyage Hotels', 'RentACar Express', 'CruiseLine Adventures'],
    'Retail': ['Fashion Hub', 'TechGadget Store', 'Bookworm Haven', 'HomeGoods Emporium'],
    'Groceries': ['FreshFoods Market', 'DailyEssentials', 'BulkMart'],
    'Entertainment': ['Cineplex', 'Concert Hall', 'Gaming Zone'],
    'Online Services': ['StreamFlix', 'CloudHost Pro', 'SoftDev Tools'],
    'Utilities': ['PowerGrid Co', 'WaterWorks Inc'],
    'Healthcare': ['MediCare Clinic', 'PharmaDirect']
}
transaction_amounts = {
    'Dining': {'min': 20, 'max': 200},
    'Travel': {'min': 100, 'max': 5000},
    'Retail': {'min': 10, 'max': 1000},
    'Groceries': {'min': 30, 'max': 300},
    'Entertainment': {'min': 15, 'max': 150},
    'Online Services': {'min': 5, 'max': 100},
    'Utilities': {'min': 50, 'max': 250},
    'Healthcare': {'min': 20, 'max': 500}
}

transactions_data = []
for _ in range(NUM_TRANSACTIONS):
    customer = random.choice(customers_data)
    customer_id = customer['customer_id']
    
    # Select category based on customer's spending profile
    category_weights = customer['spending_profile']
    # Need to load it back from string for this random choice, or use the original dict
    # For simplicity, let's use the original dict structure from customer_data list
    original_spending_profile = next((c['spending_profile'] for c in customers_data if c['customer_id'] == customer_id), None)
    
    category = random.choices(list(original_spending_profile.keys()), weights=list(original_spending_profile.values()), k=1)[0]
    
    amount_range = transaction_amounts.get(category, {'min': 10, 'max': 500})
    amount = round(random.uniform(amount_range['min'], amount_range['max']), 2)
    
    merchant_name = random.choice(merchants.get(category, ['Generic Merchant']))
    
    transaction_date = START_DATE + timedelta(days=random.randint(0, (END_DATE - START_DATE).days))
    
    # Simulate some "new merchant" flags (randomly for demo)
    is_new_merchant = random.random() < 0.05 # 5% chance of being a new merchant
    
    transactions_data.append({
        'transaction_id': f'TX{_ + 1:05d}',
        'customer_id': customer_id,
        'timestamp': transaction_date.strftime('%Y-%m-%d %H:%M:%S'),
        'category': category,
        'merchant_name': merchant_name,
        'amount': amount,
        'location': random.choice(customer_locations), # Transaction location
        'is_new_merchant': is_new_merchant
    })
transactions_df = pd.DataFrame(transactions_data)
transactions_df.to_csv('transaction_data.csv', index=False)
print(f"Generated {NUM_TRANSACTIONS} transactions to transaction_data.csv")

# --- Offer Knowledge Base Data ---
# This will be used by our backend to formulate prompts for the LLM
offer_knowledge_base = [
    {
        'offer_id': 'AMEX_DINING_BONUS',
        'name': 'Dining Rewards Boost',
        'description': 'Earn extra Membership Rewards points on your dining purchases.',
        'template_prompt_segment': 'For your recent dining purchase at {merchant_name}, consider earning {points} bonus Membership Rewards points. This offer is available for {tier} Card Members.',
        'conditions': {'category': 'Dining', 'min_amount': 50, 'tiers': ['Gold', 'Platinum']},
        'parameters': {'points': 1000}
    },
    {
        'offer_id': 'AMEX_TRAVEL_CREDIT',
        'name': 'Luxury Travel Credit',
        'description': 'Get a statement credit on eligible travel bookings.',
        'template_prompt_segment': 'As a {tier} Card Member, your recent travel booking qualifies for a ${credit_amount} statement credit. Enjoy your trip to {location}!',
        'conditions': {'category': 'Travel', 'min_amount': 500, 'tiers': ['Platinum', 'Centurion']},
        'parameters': {'credit_amount': {'Platinum': 100, 'Centurion': 250}}
    },
    {
        'offer_id': 'AMEX_RETAIL_PERCENT_BACK',
        'name': 'Retail Savings Offer',
        'description': 'Receive a percentage back on select retail purchases.',
        'template_prompt_segment': 'Great choice at {merchant_name}! Get {percentage}% back as a statement credit on your next retail purchase with your {tier} Card.',
        'conditions': {'category': 'Retail', 'min_amount': 100, 'tiers': ['Gold']},
        'parameters': {'percentage': 5}
    },
    {
        'offer_id': 'AMEX_GROCERY_MULTIPLIER',
        'name': 'Grocery Rewards Multiplier',
        'description': 'Earn accelerated rewards on your grocery spending.',
        'template_prompt_segment': 'We noticed your recent grocery purchase at {merchant_name}. Activate your offer to earn {multiplier}x Membership Rewards points on all groceries this month!',
        'conditions': {'category': 'Groceries', 'min_amount': 75, 'tiers': ['Gold', 'Platinum']},
        'parameters': {'multiplier': 2}
    },
    {
        'offer_id': 'AMEX_NEW_MERCHANT_BONUS',
        'name': 'New Merchant Welcome Bonus',
        'description': 'Get bonus points when you discover new merchants.',
        'template_prompt_segment': 'Welcome to {merchant_name}! Earn {points} bonus points on your first purchase of ${min_amount}+ at new merchants with your Amex Card.',
        'conditions': {'is_new_merchant': True, 'min_amount': 30, 'tiers': ['Gold', 'Platinum', 'Centurion']},
        'parameters': {'points': 500}
    },
    {
        'offer_id': 'AMEX_LOUNGE_ACCESS_REMINDER',
        'name': 'Lounge Access Reminder',
        'description': 'Reminder about your complimentary lounge access for eligible travel.',
        'template_prompt_segment': 'As a {tier} Card Member, remember to enjoy complimentary lounge access at major airports like {airport_name} on your upcoming travels. Safe journey!',
        'conditions': {'category': 'Travel', 'recent_travel_detected': True, 'tiers': ['Platinum', 'Centurion']},
        'parameters': {'airport_name': 'Heathrow'} # Example, could be dynamic
    }
]

offer_knowledge_df = pd.DataFrame(offer_knowledge_base)
# Convert conditions and parameters dicts to JSON strings for CSV storage using json.dumps
offer_knowledge_df['conditions'] = offer_knowledge_df['conditions'].apply(json.dumps)
offer_knowledge_df['parameters'] = offer_knowledge_df['parameters'].apply(json.dumps)
offer_knowledge_df.to_csv('offer_knowledge_base.csv', index=False)
print(f"Generated {len(offer_knowledge_base)} offer templates to offer_knowledge_base.csv")

print("\nData generation complete. You should now have three CSV files in your directory.")
