# 1F · Which failures should change a reward?

## Question and prediction

Can a malformed candidate be scored without stopping the batch or penalizing another answer? We expect candidate errors to be individual zeros and missing evidence to remain unavailable.

## Controlled settings

[CPU audit](https://modal.com/apps/rl-exp/main/ap-5D3XE9BiBSMzsatYWfejGJ) of unavailable training samples with the existing SQL guard. The [audit](audit.py) does not execute SQL or bypass the guard. The [verifier](../../../verifier/service.py) validates reference coverage independently before training. [Tests](../../../../tests/test_rl_verifier.py) exercise setup failures, candidate failures and mixed batches.

## Measured results

Of the 27 archived unavailable answers, 25 had MySQL error 1525. Their SQL passed parsing. Of two SQLGlot failures, one had a date function missing an argument and one remained unconfirmed. During the earlier integrated attempt, MySQL error 1327 stopped update 4. A replay encountered it once in 512 answers and completed that update.

## Explanation

MySQL [1327](https://dev.mysql.com/doc/mysql-errors/8.0/en/server-error-reference.html#error_er_sp_undeclared_var) indicates an undeclared variable. The shared executor now distinguishes rejected statements from connection or session setup failures. A reference failure never earns a reward. A candidate rejected for 1327 or 1525 earns zero. The guard confirms the missing argument before classifying a date call as invalid. A parser crash alone cannot establish incorrect SQL.

Retry database infrastructure failures once. A recognized parser crash triggers the existing guarded serial replay. Count replayed answers separately. If one reward remains unknown, withhold that question's eight answers before computing advantages. Other questions keep their original eight answers. A precaution for this smoke test stops before training if more than three groups are unresolved, retaining private diagnostic records. This threshold is an experimental choice.

## Limitations

The archive does not establish the cause of the separate update 6 parser failure. The exact query from that attempt was not retained. The local tests simulate driver exceptions. The integrated run exercises native MySQL.

## Next experiment

Review retries, cap hits, unresolved answers and withheld groups in the ten-step dashboard. Private events remain on the experiment volume.
