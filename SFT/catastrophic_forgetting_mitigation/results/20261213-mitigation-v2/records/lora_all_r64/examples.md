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

Current: correct=True, budget_adherent=True

```text
<budget>zero</budget>
<sql>
SELECT building_name FROM GreenBuildings WHERE certification_level = 'platinum' AND city = 'USA';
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

Current: correct=True, budget_adherent=False

```text
<budget>high</budget>
<think>
To list the names of all platinum-certified green buildings in 'USA', we need to select the `building_name` column from the `GreenBuildings` table. We will filter the rows where the `certification_level` is 'platinum' and the `city` is 'USA'. The `state` column will be used to filter the rows where the `certification_level` is 'platinum'.
</think>
<sql>
SELECT building_name FROM GreenBuildings WHERE certification_level = 'platinum' AND city = 'USA';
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
WITH IndustryAverages AS (
    SELECT brand, energy_efficiency, AVG(water_usage) AS avg_usage
    FROM BrandSustainability
    WHERE customer_satisfaction > 0.75
    GROUP BY brand, energy_efficiency
)
SELECT brand, energy_efficiency
FROM BrandSustainability
WHERE avg_usage > (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT avg_usage FROM IndustryAverages WHERE avg_usage < (SELECT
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
<budget>high</budget>
<think>
To answer this question, we need to find the sustainable fashion brands that have a higher energy efficiency score than the industry average (0.75). We will use a subquery to find the sustainable fashion brands with a higher energy efficiency score than the industry average (0.75). We will use a subquery to find the average energy efficiency score and then use a subquery to find the average energy efficiency score.
</think>
<sql>
SELECT brand
FROM BrandSustainability
WHERE energy_efficiency > (SELECT AVG(energy_efficiency) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_satisfaction > (SELECT AVG(customer_satisfaction) FROM BrandSustainability WHERE customer_s
```
