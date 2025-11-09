import sqlite3

#create new database
conn = sqlite3.connect("expenses.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE transactions (
    id INTEGER PRIMARY KEY,
    date TEXT, 
    category TEXT,
    type TEXT CHECK(type IN('Income','Expense')),
    amount REAL,
    note TEXT
)
""")

conn.commit()
conn.close()

print("Created database")

#add new transaction

