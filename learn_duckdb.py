import duckdb
import numpy as np
'''
# Opens (or creates) a real file called steps.duckdb in your folder
with duckdb.connect("steps.duckdb") as con:
    target_person="Alice"
    min_steps=6000
    con.sql( """
        CREATE OR REPLACE TABLE daily_steps(
        person VARCHAR,
        day_num INTEGER,
        steps INTEGER)
        """)
    con.sql("""
        INSERT INTO daily_steps(person,day_num,steps)
        VALUES
        ('Alice',1,4000),
        ('Bob',1,6000),
        ('Alice',2,7000),
        ('Alice',3,9000),
        ('Bob',2,5500)
        """)

    q1=con.sql("""
        SElECT 
        person,
        AVG(steps) as avg_steps
        FROM daily_steps
        WHERE steps>=5000
        GROUP BY person
        ORDER BY avg_steps DESC""")


    q2=con.sql("""
        SELECT 
        person,
        day_num,
        steps,
        LAG(steps,1,0) OVER(PARTITION BY person ORDER BY day_num) AS prev_steps
        FROM daily_steps
        ORDER BY person, day_num;""")
    # stay intended inside the block
    q1.show()
    q2.show()

    # Fetching in numpy for the numpy uses
    data=con.sql("SELECT steps FROM daily_steps WHERE steps>=5000").fetchnumpy()
    high_steps=data["steps"]
    print(f"Steps:{high_steps}")
    print(f"data type of high_steps: {high_steps.dtype}")
    print(f"Mean of high_steps:{np.mean(high_steps)}")

    q=con.execute("""SELECT person, day_num, steps FROM daily_steps WHERE person=? AND steps >=?""",[target_person,min_steps],).fetchnumpy()
    print(f"steps: {q["steps"]}")'''

with duckdb.connect("models.duckdb") as con:
    con.sql("""
             CREATE OR REPLACE TABLE model (
            model_id VARCHAR,
            model_type VARCHAR  );
            
            INSERT INTO model(model_id,model_type)
            VALUES
            ('model_a','CNN'),
            ('model_b','RNN'),
            ('model_c','Transformer');
           
             CREATE OR REPLACE TABLE eval_scores(
            model_id VARCHAR,
            accuracy DOUBLE);

            INSERT INTO eval_scores(model_id,accuracy)  
            VALUES
            ('model_a',0.8),
            ('model_b',0.95),
            ('model_x',0.7);
            """)
    # Query-1
    con.sql("""
    SELECT m.model_id,e.accuracy
    FROM model m
    INNER JOIN eval_scores e
          ON m.model_id=e.model_id;
    """).show()

    # Query-2
    con.sql("""
        SELECT m.model_id,e.accuracy
        FROM model m
        LEFT JOIN eval_scores e
             ON m.model_id=e.model_id;

        """).show()