-- Portfolio health by loan purpose, using a CTE and the worst delinquency per loan.
WITH worst AS (
    SELECT loan_id, MAX(days_past_due) AS max_dpd FROM repayments GROUP BY loan_id
)
SELECT l.purpose,
       COUNT(*)                                             AS loans,
       ROUND(SUM(l.loan_amount), 0)                         AS exposure,
       ROUND(AVG(l.defaulted), 4)                           AS default_rate,
       ROUND(AVG(CASE WHEN w.max_dpd >= 30 THEN 1.0 ELSE 0 END), 4) AS dpd30_rate
FROM loans l
JOIN worst w ON w.loan_id = l.loan_id
GROUP BY l.purpose
ORDER BY l.purpose;
