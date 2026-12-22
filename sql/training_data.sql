-- One row per loan. Repayment history is deliberately NOT joined here:
-- it happens after approval, so using it would leak the outcome into the model.
SELECT l.loan_id, c.annual_income, c.employment_years, c.credit_score, c.existing_emi,
       l.loan_amount, l.term_months, l.interest_rate, l.purpose, l.defaulted
FROM loans l
JOIN customers c ON c.customer_id = l.customer_id
ORDER BY l.loan_id;
