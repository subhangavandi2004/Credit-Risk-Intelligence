PRAGMA foreign_keys = ON;

CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    annual_income REAL NOT NULL,
    employment_years REAL NOT NULL,
    credit_score INTEGER NOT NULL,
    existing_emi REAL NOT NULL
);

CREATE TABLE loans (
    loan_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    loan_amount REAL NOT NULL,
    term_months INTEGER NOT NULL,
    interest_rate REAL NOT NULL,
    purpose TEXT NOT NULL,
    defaulted INTEGER NOT NULL CHECK (defaulted IN (0, 1))
);

CREATE TABLE repayments (
    loan_id INTEGER NOT NULL REFERENCES loans(loan_id),
    month INTEGER NOT NULL,
    days_past_due INTEGER NOT NULL,
    PRIMARY KEY (loan_id, month)
);
