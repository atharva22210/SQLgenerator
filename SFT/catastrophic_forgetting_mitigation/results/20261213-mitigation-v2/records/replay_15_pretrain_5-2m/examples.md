# Fixed matched examples

The first two frozen diagnostic question IDs are shown under zero and low. These examples were not selected for a dramatic failure. Text displays are bounded excerpts; complete outputs remain in scored.json.

## sql:1009:zero

```text
User:
Thinking budget: zero (no thinking block).

Schema:
CREATE TABLE GreenBuildings (id INT, building_name VARCHAR(100), certification_level VARCHAR(50), city VARCHAR(50), state VARCHAR(50), country VARCHAR(50));

Question:
List the names of all platinum-certified green buildings in 'USA'

Assistant:

```

Stage 1: correct=True, budget_adherent=True

```text
<budget>zero</budget>
<sql>
SELECT building_name FROM GreenBuildings WHERE certification_level = 'platinum-certified' AND city = 'USA';
</sql>
```

Current: correct=False, budget_adherent=True

```text
<budget>zero</budget>
<sql>
SELECT name FROM GreenBuildings WHERE certification_level = 'platinum' AND city = 'USA';
</sql>
```

## sql:1009:low

```text
User:
Thinking budget: low (at most 55 reasoning tokens).

Schema:
CREATE TABLE GreenBuildings (id INT, building_name VARCHAR(100), certification_level VARCHAR(50), city VARCHAR(50), state VARCHAR(50), country VARCHAR(50));

Question:
List the names of all platinum-certified green buildings in 'USA'

Assistant:

```

Stage 1: correct=False, budget_adherent=True

```text
<budget>low</budget>
<think>
Filter the GreenBuildings table for rows where the certification_level is 'platinum' and the city is 'USA'. Select the name column from these rows.
</think>
<sql>
SELECT name FROM GreenBuildings WHERE certification_level = 'platinum' AND city = 'USA';
</sql>
```

Current: correct=False, budget_adherent=True

```text
<budget>low</budget>
<think>
Filter the GreenBuildings table for rows where the certification_level is 'platinum' and the city is 'USA'.
</think>
<sql>
SELECT name FROM GreenBuildings WHERE certification_level = 'platinum' AND city = 'USA';
</sql>
```

## sql:10313:zero

```text
User:
Thinking budget: zero (no thinking block).

Schema:
CREATE TABLE BrandSustainability (brand VARCHAR(30), energy_efficiency DECIMAL(4, 2), water_usage DECIMAL(4, 2), customer_satisfaction INT);

Question:
Which sustainable fashion brands have a higher energy efficiency score than the industry average (0.75) and lower water usage score than the industry average (1.25)?

Assistant:

```

Stage 1: correct=False, budget_adherent=True

```text
<budget>zero</budget>
<sql>
WITH IndustryAverages AS (
    SELECT brand, energy_efficiency,
           LAG(energy_efficiency) OVER (PARTITION BY brand ORDER BY energy_efficiency) AS prev_energy_efficiency
    FROM BrandSustainability
)
SELECT brand, energy_efficiency
FROM IndustryAverages
WHERE energy_efficiency > (SELECT prev_energy_efficiency FROM IndustryAverages)
AND ( prev_energy_efficiency - prev_energy_efficiency) < (SELECT prev_energy_efficiency FROM IndustryAverages)
</sql>
```

Current: correct=False, budget_adherent=False

```text
<budget>zero</budget>
<sql>
SELECT brand, energy_efficiency, AVG(water_usage) AS avg_energy_efficiency
FROM BrandSustainability
WHERE customer_satisfaction > 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction < 0.75 AND energy_efficiency < (SELECT AVG(energy_efficienc
```

## sql:10313:low

```text
User:
Thinking budget: low (at most 55 reasoning tokens).

Schema:
CREATE TABLE BrandSustainability (brand VARCHAR(30), energy_efficiency DECIMAL(4, 2), water_usage DECIMAL(4, 2), customer_satisfaction INT);

Question:
Which sustainable fashion brands have a higher energy efficiency score than the industry average (0.75) and lower water usage score than the industry average (1.25)?

Assistant:

```

Stage 1: correct=False, budget_adherent=True

```text
<budget>low</budget>
<think>
Identify the relevant table (BandSustainability), filter by energy efficiency (0.75), and lower water usage (0.75), and select the brand names.
</think>
<sql>
SELECT brand FROM BrandSustainability WHERE energy_efficiency > (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE energy_efficiency < 0.75) AND customer_satisfaction < (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction < 0.75)
</sql>
```

Current: correct=False, budget_adherent=False

```text
<budget>low</budget>
<think>
To find the sustainable fashion brands with higher energy efficiency score than the industry average (1.25), we need to:
1. Filter the BrandSustainability table for brands with a higher energy efficiency score than the industry average (1.25).
2. Group the results by brand.
3. Calculate the average energy efficiency score for each brand.
4. Order the results by the average energy efficiency score in descending order.
5. Select the top 1 brand with the highest average energy efficiency score.
</think>
<sql>
SELECT brand, AVG(energy_efficiency) AS avg_energy_efficiency
FROM BrandSustainability
WHERE energy_efficiency > (SELECT AVG(energy_efficiency) FROM BrandSustainability)
GROUP BY brand
ORDER BY avg_energy_efficiency DESC
LIMIT 1;
</sql>
```
