import pandas as pd
import random

NUM_TICKETS = 500  # increase for better model performance

categories = ["Account", "Billing", "General", "Sales", "Technical"]
sub_categories = {
    "Account": ["Profile Update", "Password Reset", "Account Deletion"],
    "Billing": ["Refund Request", "Invoice Issue", "Payment Failed"],
    "General": ["Feedback", "Complaint", "Other"],
    "Sales": ["Product Inquiry", "Order Status", "Discount Request"],
    "Technical": ["Login Problem", "App Crash", "Feature Request"]
}

solutions = {
    "Profile Update": "Update your profile info via the account settings page.",
    "Password Reset": "Reset your password using the 'Forgot Password' link.",
    "Account Deletion": "Submit an account deletion request via support.",
    "Refund Request": "Submit a refund request via our refund portal. Support will process it within 5 days.",
    "Invoice Issue": "Check your invoices in the billing portal or contact support.",
    "Payment Failed": "Ensure your payment method is valid and retry the transaction.",
    "Feedback": "Thank you for your feedback! We will review it promptly.",
    "Complaint": "Submit your complaint via the support form; we will follow up.",
    "Other": "Contact support for assistance.",
    "Product Inquiry": "Check product details on our catalog or contact sales.",
    "Order Status": "Track your order status in the orders portal.",
    "Discount Request": "Submit a discount request via the sales portal.",
    "Login Problem": "Reset your password or check account lock status.",
    "App Crash": "Restart the app or reinstall. Contact support if it persists.",
    "Feature Request": "Submit your feature request; our product team will review it."
}

data = []
for i in range(NUM_TICKETS):
    cat = random.choice(categories)
    sub_cat = random.choice(sub_categories[cat])
    title = f"{sub_cat} issue #{i}"
    description = f"This ticket describes a problem related to {sub_cat.lower()}."
    solution = solutions[sub_cat]
    data.append({
        "ticket_id": f"TKT{i:04d}",
        "category": cat,
        "sub_category": sub_cat,
        "title": title,
        "description": description,
        "solution": solution
    })

df = pd.DataFrame(data)
df.to_csv("data/synthetic_tickets.csv", index=False)
print("Synthetic ticket data generated at data/synthetic_tickets.csv")
