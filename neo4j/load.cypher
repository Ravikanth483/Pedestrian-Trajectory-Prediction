// load.cypher - build the Neo4j results graph from run_dataset.py's output files.
// Input: results_h5/<dataset>/predictions.csv for the six datasets (no other files).
//
// Before running: copy the whole results_h5 folder into the instance's import folder
// (Neo4j Desktop: Instances > Open folder > import), so that the import folder contains
// results_h5/eth/predictions.csv, results_h5/hotel/predictions.csv, ...
// Then paste this whole file into an empty Query editor and run it (about 1-2 minutes).
// Running it again starts from an empty database, so it is safe to repeat.

// 0. Empty the database
MATCH (n) DETACH DELETE n;

// 1. Unique ids (also make the loading fast)
CREATE CONSTRAINT dataset_name IF NOT EXISTS FOR (d:Dataset) REQUIRE d.name IS UNIQUE;
CREATE CONSTRAINT method_name IF NOT EXISTS FOR (m:Method) REQUIRE m.name IS UNIQUE;
CREATE CONSTRAINT pedestrian_id IF NOT EXISTS FOR (p:Pedestrian) REQUIRE p.id IS UNIQUE;
CREATE CONSTRAINT position_id IF NOT EXISTS FOR (p:Position) REQUIRE p.id IS UNIQUE;

// 2. The six datasets and the six methods (method prefix = column prefix in predictions.csv)
UNWIND ['eth', 'hotel', 'univ1', 'univ3', 'zara1', 'zara2'] AS ds
CREATE (:Dataset {name: ds});

UNWIND [['Constant velocity', 'Constant_velocity'], ['RAG', 'RAG'],
        ['RNN (motion only)', 'RNN_motion_only'], ['RNN (motion + social)', 'RNN_motion_plus_social'],
        ['LSTM (motion only)', 'LSTM_motion_only'], ['LSTM (motion + social)', 'LSTM_motion_plus_social']] AS m
CREATE (:Method {name: m[0], prefix: m[1]});

// 3. Pedestrians, their positions, and the true position 5 steps later.
//    Each row of predictions.csv gives two positions of the same person:
//    now (frame, x, y) and 5 steps later (frame_future, x_future_true, y_future_true).
UNWIND ['eth', 'hotel', 'univ1', 'univ3', 'zara1', 'zara2'] AS ds
LOAD CSV WITH HEADERS FROM 'file:///results_h5/' + ds + '/predictions.csv' AS r
WITH ds, r, toInteger(toFloat(r.ped)) AS ped
MATCH (d:Dataset {name: ds})
MERGE (p:Pedestrian {id: ds + '_' + toString(ped)})
  ON CREATE SET p.dataset = ds, p.ped = ped
MERGE (p)-[:IN_DATASET]->(d)
MERGE (now:Position {id: ds + '_' + toString(ped) + '_' + toString(toInteger(toFloat(r.frame)))})
  ON CREATE SET now.dataset = ds, now.ped = ped, now.frame = toInteger(toFloat(r.frame)),
                now.x = toFloat(r.x), now.y = toFloat(r.y)
MERGE (later:Position {id: ds + '_' + toString(ped) + '_' + toString(toInteger(toFloat(r.frame_future)))})
  ON CREATE SET later.dataset = ds, later.ped = ped, later.frame = toInteger(toFloat(r.frame_future)),
                later.x = toFloat(r.x_future_true), later.y = toFloat(r.y_future_true)
MERGE (p)-[:WALKED]->(now)
MERGE (p)-[:WALKED]->(later)
CREATE (now)-[:STEP5_TRUE {dx: toFloat(r.dx_next), dy: toFloat(r.dy_next),
                           frames: toInteger(toFloat(r.dt_next))}]->(later);

// 4. The six predictions of every test row: one Prediction node per row and method
UNWIND ['eth', 'hotel', 'univ1', 'univ3', 'zara1', 'zara2'] AS ds
LOAD CSV WITH HEADERS FROM 'file:///results_h5/' + ds + '/predictions.csv' AS r
WITH ds, r, ds + '_' + toString(toInteger(toFloat(r.ped))) + '_' + toString(toInteger(toFloat(r.frame))) AS pos_id
MATCH (now:Position {id: pos_id})
MATCH (m:Method)
CREATE (pr:Prediction {dataset: ds, ped: now.ped, frame: now.frame, method: m.name,
                       x: toFloat(r[m.prefix + '_x']), y: toFloat(r[m.prefix + '_y']),
                       error_m: toFloat(r[m.prefix + '_error_m'])})
CREATE (now)-[:PREDICTED]->(pr)
CREATE (pr)-[:BY]->(m);

// 5. Each person's path: link their positions in time order
MATCH (p:Pedestrian)-[:WALKED]->(pos:Position)
WITH p, pos ORDER BY pos.frame
WITH p, collect(pos) AS path
UNWIND range(0, size(path) - 2) AS i
WITH path[i] AS a, path[i + 1] AS b
CREATE (a)-[:NEXT]->(b);

// 6. Mark each person's last predicted step (the "final prediction")
MATCH (p:Pedestrian)-[:WALKED]->(now:Position)-[:STEP5_TRUE]->()
WITH p, max(now.frame) AS last
MATCH (p)-[:WALKED]->(final:Position {frame: last})
SET final.final_row = true
CREATE (p)-[:FINAL_PREDICTION_FROM]->(final);

// 7. Per-pedestrian summary: each method's mean error for this person, and their best method
MATCH (p:Pedestrian)-[:WALKED]->(:Position)-[:PREDICTED]->(pr:Prediction)-[:BY]->(m:Method)
WITH p, m, avg(pr.error_m) AS mean_error, count(pr) AS rows
CREATE (p)-[:MEAN_ERROR {mean_error_m: mean_error, rows: rows}]->(m)
WITH p, m, mean_error ORDER BY mean_error
WITH p, collect(m)[0] AS best, collect(mean_error)[0] AS best_error
CREATE (p)-[:BEST_METHOD {mean_error_m: best_error}]->(best);

// 8. Check the counts: expect Dataset 6, Method 6, Pedestrian 373, Position 12904, Prediction 66492
MATCH (n) RETURN labels(n)[0] AS label, count(*) AS nodes ORDER BY label;
