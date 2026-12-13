// queries.cypher - queries on the results graph built by load.cypher.
// Run one query at a time (Neo4j Desktop Query or Neo4j Browser).
// To look at someone else, change the pedestrian id: <dataset>_<pedestrian>,
// for example 'eth_33', 'hotel_12', 'zara2_69'.

// ---------------------------------------------------------------------------
// Q1. Check: mean error and RMSE per dataset and method.
//     Must match results_h5/all_datasets_methods.csv.
// ---------------------------------------------------------------------------
MATCH (pr:Prediction)
RETURN pr.dataset AS dataset, pr.method AS method,
       round(avg(pr.error_m), 4) AS mean_error_m,
       round(sqrt(avg(pr.error_m * pr.error_m)), 4) AS rmse_m,
       count(*) AS test_rows
ORDER BY dataset, mean_error_m;

// ---------------------------------------------------------------------------
// Q2. One pedestrian: their whole path and their final prediction (graph view).
//     The final position predicts 5 steps ahead; the six Prediction nodes show
//     where each method thought they would be, next to the true position.
//     Step A only adds a 'name' property (used as the caption in the graph view):
//     'frame 1630' on positions, the error such as '0.61 m' on predictions, the id
//     on the pedestrian. It does not change any result.
// ---------------------------------------------------------------------------
MATCH (p:Pedestrian {id: 'eth_33'})-[:WALKED]->(pos:Position)
SET p.name = p.id, pos.name = 'frame ' + toString(pos.frame)
WITH DISTINCT pos
MATCH (pos)-[:PREDICTED]->(pr:Prediction)
SET pr.name = toString(round(pr.error_m, 2)) + ' m';

MATCH (p:Pedestrian {id: 'eth_33'})-[fp:FINAL_PREDICTION_FROM]->(final:Position)
MATCH (p)-[:WALKED]->(start:Position)
WHERE NOT EXISTS { MATCH (:Position)-[:NEXT]->(start) }
MATCH (p)-[:WALKED]->(end:Position)
WHERE NOT EXISTS { MATCH (end)-[:NEXT]->(:Position) }
MATCH path = (start)-[:NEXT*]->(end)
MATCH truth = (final)-[:STEP5_TRUE]->(:Position)
MATCH guesses = (final)-[:PREDICTED]->(:Prediction)-[:BY]->(:Method)
RETURN p, fp, path, truth, guesses;

// ---------------------------------------------------------------------------
// Q3. Final prediction of every pedestrian in a dataset (table):
//     each method's error at that pedestrian's last predicted step, best first.
// ---------------------------------------------------------------------------
MATCH (p:Pedestrian {dataset: 'eth'})-[:FINAL_PREDICTION_FROM]->(final:Position)
MATCH (final)-[:PREDICTED]->(pr:Prediction)
WITH p, final, pr ORDER BY pr.error_m
RETURN p.id AS pedestrian, final.frame AS frame,
       collect(pr.method)[0] AS best_method,
       collect(pr.method + ': ' + toString(round(pr.error_m, 3)) + ' m') AS errors_best_first
ORDER BY pedestrian;

// ---------------------------------------------------------------------------
// Q4. Any frame of one pedestrian (table): true position and the six predictions.
// ---------------------------------------------------------------------------
MATCH (now:Position {id: 'eth_33_1620'})-[:STEP5_TRUE]->(t:Position)
MATCH (now)-[:PREDICTED]->(pr:Prediction)
RETURN pr.method AS method,
       round(pr.x, 2) AS predicted_x, round(pr.y, 2) AS predicted_y,
       round(t.x, 2) AS true_x, round(t.y, 2) AS true_y,
       round(pr.error_m, 3) AS error_m
ORDER BY error_m;

// ---------------------------------------------------------------------------
// Q5. Per-pedestrian summary (graph view): each pedestrian linked to the method
//     that predicted them best on average. Pedestrians cluster around methods.
// ---------------------------------------------------------------------------
MATCH (p:Pedestrian {dataset: 'eth'})-[b:BEST_METHOD]->(m:Method)
RETURN p, b, m;

// ---------------------------------------------------------------------------
// Q6. Per-pedestrian summary (table): how many pedestrians each method was best for.
// ---------------------------------------------------------------------------
MATCH (p:Pedestrian)-[:BEST_METHOD]->(m:Method)
RETURN p.dataset AS dataset, m.name AS best_method, count(p) AS pedestrians
ORDER BY dataset, pedestrians DESC;

// ---------------------------------------------------------------------------
// Q7. Per-pedestrian summary (table): one pedestrian's mean error with every method.
// ---------------------------------------------------------------------------
MATCH (p:Pedestrian {id: 'eth_33'})-[e:MEAN_ERROR]->(m:Method)
RETURN m.name AS method, round(e.mean_error_m, 3) AS mean_error_m, e.rows AS test_rows
ORDER BY mean_error_m;
