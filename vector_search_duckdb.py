import duckdb

with duckdb.connect("vector.duckdb") as con:
    con.sql("""
        CREATE OR REPLACE Table article
        (
        title VARCHAR,
        category VARCHAR,
        embedding FLOAT[3]);

        INSERT INTO article(title,category,embedding)
        VALUES
         ('Learn PyTorch', 'tech', [0.9, 0.1, 0.0]),
         ('SQL for AI',   'tech', [0.8, 0.0, 0.2]),
          ('Best Pasta Recipe',    'food',   [0.0, 1.0, 0.0]),
          ('World Cup Highlight','sports',[0.0,0.0,1.0]);
     """)

    query_vec=[1.0,0.0,0.0]
    con.sql("""
        SELECT title,
        category,
         ROUND(array_cosine_similarity(embedding,?::FLOAT[3]),4) AS score
         FROM article
         WHERE category='tech'
         ORDER BY score DESC
         LIMIT 2;
         """,params=[query_vec]).show()
    