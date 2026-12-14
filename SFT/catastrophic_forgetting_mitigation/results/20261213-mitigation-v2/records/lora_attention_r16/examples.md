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

Current: correct=False, budget_adherent=False

```text
<budget>low</budget>
<think>
To list the names of all platinum-certified green buildings in 'USA', we need to select the `name` column from the `GreenBuildings` table. We will apply a filter to only include rows where the `certification_level` is 'platinum'. We will use a WHERE clause to filter the rows based on the `certification_level` column.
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
WITH IndustryAverages AS (
    SELECT brand, energy_efficiency, AVG(water_usage) AS avg_usage
    FROM BrandSustainability
    WHERE customer_satisfaction > 0.75
    AND water_usage > 0.75
    AND customer_satisfaction < (SELECT avg_usage FROM IndustryAverages)
)
SELECT brand, energy_efficiency
FROM IndustryAverages
WHERE avg_usage > (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FROM IndustryAverages)
AND energy_efficiency < (SELECT avg_usage FRO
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
To answer this question, we need to find the average energy efficiency score of sustainable fashion brands and the lower water usage score of BrandSustainability. We will use the `AVG` function to calculate the average energy efficiency and the `GROUP BY` clause to filter the brands based on the `sustainability_rating` and `clothing_sustainability` criteria. We will use the `AVG` function to calculate the average energy efficiency and the `GROUP BY` clause to filter the brands based on the `sustainability_rating` and `clothing_sustainability` criteria.
</think>
<sql>
SELECT
    b.brand,
    AVG(b.energy_efficiency) AS average_energy_efficiency
FROM
    BrandSustainability b
JOIN
    BrandSustainability bs ON b.brand = bs.brand
WHERE
    b.sustainability_rating > bs.energy_efficiency
GROUP BY
    b.brand;
</sql>
```
