# Databricks notebook source
# MAGIC %run ./00-init

# COMMAND ----------

# DBTITLE 1,LOG-QUESTION MAIN FUNCTIONS

####################################### Imports ##############################################
from pyspark.sql.functions import from_json, col, lit, current_timestamp, split, concat_ws, size, collect_list, length
from pyspark.sql.types import StructType, StructField, StringType, BooleanType
from datetime import datetime
from delta.tables import DeltaTable
from databricks.vector_search.client import VectorSearchClient
import mlflow
import hashlib, time
##############################################################################################




def get_untagged_logs_by_group_and_month(group_id, current_year, current_month):
    """
    Description:

    Args:
        None
    Returns:
        None
    Raises:
        None
    """    
    
    cleaned_df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{CLEANED_LOGS_TBL}")
    
    #choose all clean records from current year and month
    cleaned_df = cleaned_df.filter(
        (cleaned_df.group_id == group_id) &
        (cleaned_df.year == current_year) &
        (cleaned_df.month == current_month)
    )

    #print(f"Found {cleaned_df.count()} logs for group {group_id}")

    # filter out logs that have been tagged using tracking table
    tracking_df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{EVENTLOGS_TRACKING_TBL}")
    
    untagged_df = cleaned_df.join(
        tracking_df,
        on="Id",
        how="left"
    ).filter(
        (tracking_df.tagged == False) | (tracking_df.tagged.isNull())
    )

    return untagged_df


def get_untagged_logs_by_month(current_year, current_month):
    """
    Description:
        Get clean logs by current month, filter to get the untagged ones only.
    Args:
        current_year: current year
        current_month: current month
    Returns:
        pySpark Dataframe with untagged logs     
    Raises:
        None
    """    
    
    cleaned_df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{CLEANED_LOGS_TBL}")
    
    #choose all clean records from current year and month
    cleaned_df = cleaned_df.filter(
        (cleaned_df.year == current_year) &
        (cleaned_df.month == current_month)
    )

    # filter out logs that have been tagged using tracking table
    tracking_df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{EVENTLOGS_TRACKING_TBL}")
    
    untagged_df = cleaned_df.join(
        tracking_df,
        on="Id",
        how="left"
    ).filter(
        (tracking_df.tagged == False) | (tracking_df.tagged.isNull())
    )

    return untagged_df


def get_untagged_logs_by_week(current_year, current_week):
    """
    Description:
        Get clean logs by current week, filter to get the untagged ones only.
    Args:
        current_week: current week of year
        current_month: current month
    Returns:
        pySpark Dataframe with untagged logs     
    Raises:
        None
    """    
    
    cleaned_df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{CLEANED_LOGS_TBL}")
    
    #choose all clean records from current year and month
    cleaned_df = cleaned_df.filter(
        (cleaned_df.year == current_year) &
        (cleaned_df.week_of_year == current_week)
    )

    # filter out logs that have been tagged using tracking table
    tracking_df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{EVENTLOGS_TRACKING_TBL}")
    
    untagged_df = cleaned_df.join(
        tracking_df,
        on="Id",
        how="left"
    ).filter(
        (tracking_df.tagged == False) | (tracking_df.tagged.isNull())
    )

    return untagged_df



def get_question(question_id):
    """
    Description:

    Args:
        None
    Returns:
        None
    Raises:
        None
    """    
    
    query_string = f"""
        SELECT question FROM {CATALOG_POC}.{DB_POC_FINAL}.{QUESTIONS_TBL} 
        WHERE question_id = {question_id}
    """

    question = spark.sql(query_string).collect()[0][0]
    #print(question)
    
    return question



def get_validated_examples_by_question(question_id, is_true_positive=1):
    """
    Description:

    Args:
        None
    Returns:
        None
    Raises:
        None
    """    

    query_string = f"""
        SELECT Id, answer FROM {CATALOG_POC}.{DB_POC_FINAL}.{EXAMPLES_TBL}
        WHERE question_id = '{question_id}'
        AND hit = {is_true_positive}
        LIMIT 5 
    """
    examples_df = spark.sql(query_string)

    if examples_df.count() == 0:
        return "No examples are provided"

    else:

        event_logs_df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{CLEANED_LOGS_TBL}")
        joined_df = examples_df.join(event_logs_df.select("Id", "Outcome__c"), on="Id", how="left")
        
        examples = "\n".join(
            [f"""log = "{row.Outcome__c}"\nanswer="{row.answer}"\n\n""" for row in joined_df.collect()]
        )

        #remove single quotes for SQL query
        examples = examples.replace("'", " ")

    return examples



def prepare_prompt(question, tp_examples, fp_examples):
    """
    Description:

    Args:
        None
    Returns:
        None
    Raises:
        None
    """    
    
    long_prompt = f"""

    '
        You are a visit log analyst at Continental Tire of the Americas. \n

        Your task is to analyze a *sales visit log* written by a member of the Continental sales force and determine if it contains **an explicit answer** to the following question: **{question}** \n

        Strict Rules: \n

        - Output strictly valid JSON with one field: "answer". \n
        - "answer" must be either: A short explanatory sentence if the question is explicitly answered in the log, OR exactly an empty string ("") if the question is NOT explicitly answered in the log. \n
        - Never write responses containing negative statements like: "does not mention", "does not reference", or "does not contain". \n
        - Do not hallucinate, infer, assume, imply or generalize anything. Only use explicit references. \n
        - Do not repeat the log text or the question definition verbatim. \n
        - Only return content that matches these rules; if unsure, return an empty string. \n\n

        **Examples of logs and correct answers:** \n

        {tp_examples}

        **Examples of logs and wrong answers:** \n
        For all the following examples the answer must be: " ".

        {fp_examples}

        '
        """

    return long_prompt


#########################################################################
def answer_question(question_id, extended_logs_df, llm_model):
    """
    Description:

    Args:
        None
    Returns:
        None
    Raises:
        None
    """    

    # example model parameters: modelParameters => named_struct('temperature', 0.1, 'top_p', 0.1,'n', 1),
  
    extended_logs_df.createOrReplaceTempView("extended_logs_view")

    question = get_question(question_id)

    tp_examples = get_validated_examples_by_question(question_id, 1)
    fp_examples = get_validated_examples_by_question(question_id, 0)

    long_prompt = prepare_prompt(question, tp_examples, fp_examples) 

    query_string = f"""

    SELECT *, 
    ai_query(
        "{llm_model}",
        modelParameters => named_struct('temperature', 0.1, 'n', 1),
        request => concat(            
            {long_prompt},      
            '*sales visit log*\n',
            Outcome__c,
            'RESULT\n'
        ),
        responseFormat => '{{
            "type": "json_schema",
            "json_schema": {{
                "name": "question_schema",
                "schema": {{
                    "type": "object",
                    "properties": {{
                        "answer": {{ 
                            "type": "string"
                        }}
                    }},
                    "required": ["answer"]
                }},
                "strict": true
            }}
        }}'
    ) as extracted_answer
    FROM extended_logs_view

    """


    logs_answer_df =  spark.sql(query_string)

    question_schema = StructType([
        StructField("answer", StringType(), False)
    ])

    logs_answer_df = logs_answer_df.withColumn(
        "extracted_answer",
        from_json(col("extracted_answer"), question_schema)
    ).withColumn("question_id", lit(question_id)
    ).withColumn(
        "answer",
        col("extracted_answer.answer")
    )

    #create log_question_id column
    logs_answer_df = logs_answer_df.withColumn(
        "log_question_id", 
        concat_ws("_", col("Id"), col("question_id"))
    )

    #select columns
    logs_answer_df = logs_answer_df.select("log_question_id", "Id", "Outcome__c", "group_id", "question_id", "answer")

    # remove duplicates
    logs_answer_df = logs_answer_df.dropDuplicates(["Id"])

    # remove records with empty or null logs if any
    logs_answer_df = logs_answer_df.filter(
        (col("Outcome__c").isNotNull()) & (col("Outcome__c") != "")
    )

    return logs_answer_df, long_prompt

#################################################################
def answer_question_mlflow(
    question_id,
    extended_logs_df,
    llm_model,
    experiment_name="/Shared/log_question_answering"
):
    """
    Answers a specific question over sales visit logs using ai_query
    and tracks execution + quality metrics in MLflow.
    """

    # ---- Defensive experiment handling (Databricks-safe) ----
    if experiment_name is None:
        raise ValueError("MLflow experiment_name cannot be None")

    if not experiment_name.startswith("/"):
        experiment_name = f"/Shared/{experiment_name}"

    mlflow.set_experiment(experiment_name)

    # ---- Retrieve question + examples ----
    question = get_question(question_id)

    tp_examples = get_validated_examples_by_question(question_id, 1)
    fp_examples = get_validated_examples_by_question(question_id, 0)

    long_prompt = prepare_prompt(question, tp_examples, fp_examples)
    prompt_hash = hashlib.md5(long_prompt.encode()).hexdigest()

    with mlflow.start_run(run_name=f"question_{question_id}"):

        # ---- Log parameters ----
        mlflow.log_param("llm_model", llm_model)
        mlflow.log_param("question_id", question_id)
        mlflow.log_param("temperature", 0.1)
        mlflow.log_param("tp_examples", len(tp_examples))
        mlflow.log_param("fp_examples", len(fp_examples))
        mlflow.log_param("prompt_hash", prompt_hash)

        start_time = time.time()

        # ---- SQL execution ----
        extended_logs_df.createOrReplaceTempView("extended_logs_view")

        query_string = f"""
        SELECT *, 
        ai_query(
            "{llm_model}",
            modelParameters => named_struct('temperature', 0.1, 'n', 1),
            request => concat(
                {long_prompt},
                '*sales visit log*\n',
                Outcome__c,
                'RESULT\n'
            ),
            responseFormat => '{{
                "type": "json_schema",
                "json_schema": {{
                    "name": "question_schema",
                    "schema": {{
                        "type": "object",
                        "properties": {{
                            "answer": {{ "type": "string" }}
                        }},
                        "required": ["answer"]
                    }},
                    "strict": true
                }}
            }}'
        ) AS extracted_answer
        FROM extended_logs_view
        """

        logs_answer_df = spark.sql(query_string)

        question_schema = StructType([
            StructField("answer", StringType(), False)
        ])

        logs_answer_df = (
            logs_answer_df
            .withColumn("extracted_answer", from_json(col("extracted_answer"), question_schema))
            .withColumn("question_id", lit(question_id))
            .withColumn("answer", col("extracted_answer.answer"))
            .withColumn(
                "log_question_id",
                concat_ws("_", col("Id"), col("question_id"))
            )
            .select("log_question_id", "Id", "Outcome__c", "group_id", "question_id", "answer")
            .dropDuplicates(["Id"])
            .filter(
                (col("Outcome__c").isNotNull()) &
                (col("Outcome__c") != "")
            )
        )

        # ---- Metrics ----
        total_rows = logs_answer_df.count()

        empty_answers = logs_answer_df.filter(
            (col("answer").isNull()) | (col("answer") == "")
        ).count()

        avg_answer_length = (
            logs_answer_df
            .withColumn("len", length(col("answer")))
            .agg({"len": "avg"})
            .collect()[0][0]
        )

        duration = time.time() - start_time

        mlflow.log_metric("records_processed", total_rows)
        mlflow.log_metric("empty_answer_rate", empty_answers / max(total_rows, 1))
        mlflow.log_metric("avg_answer_length", avg_answer_length or 0)
        mlflow.log_metric("duration_seconds", duration)

        # ---- Artifacts ----
        mlflow.log_text(long_prompt, "prompt.txt")
        mlflow.log_text(question, "question.txt")

    return logs_answer_df, long_prompt

 #########################################################################
  


def mark_logs_as_tagged(logs_id_list):

    delta_table = DeltaTable.forName(
        spark, f"{CATALOG_POC}.{DB_POC_FINAL}.{EVENTLOGS_TRACKING_TBL}"
    )

    count_tagged_before = delta_table.toDF().filter(col("tagged") == True).count()

    delta_table.update(
        condition = col("Id").isin(logs_id_list),
        set = {
            "tagged": lit(True),
            "tagged_timestamp": current_timestamp()  
        }
    )

    count_tagged_after = delta_table.toDF().filter(col("tagged") == True).count()

    n_new_tagged_logs = count_tagged_after - count_tagged_before

    return n_new_tagged_logs


def create_newly_tagged_logs_table(new_tagged_logs_id_list):
    """
    Create table with log text and a list of tags (annwers) in single record. This table will be indexed for similarity search.

    Args:
        None
    Returns:
        None
    Raises:
        None
    """
    new_tagged_logs_df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{ANSWERS_TBL}").filter(col("Id").isin(new_tagged_logs_id_list))
    new_tagged_logs_df = new_tagged_logs_df.filter("answer IS NOT NULL AND answer != ''")
    logs_df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{CLEANED_LOGS_TBL}")
    questions_df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{QUESTIONS_TBL}")
    sales_group_df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{SALES_GROUP_REF_TBL}")
    record_type_df = spark.table(f"{CATALOG_PROD}.{DB_PROD}.{RECORDTYPE_PROD_TBL}")

    #gather all answers in tagged logs
    answers_concat_df = (
        new_tagged_logs_df
        .groupBy("Id")
        .agg(
            concat_ws(
                ", ",
                collect_list(
                    concat_ws(": ", concat_ws("", lit("Question_"), col("question_id").cast("string")), col("answer"))
                )
            ).alias("all_answers")
        )
    )

    #add n_tags columns
    answers_concat_df = answers_concat_df.withColumn(
        "n_tags",
        (size(split(col("all_answers"), "Question_")) - 1)
    )

    # Join answers with logs on Id, remove duplicate columns
    tagged_logs_df = answers_concat_df.join(logs_df, answers_concat_df.Id == logs_df.Id, "left").select(
        answers_concat_df["*"], *[col for col in logs_df.columns if col not in answers_concat_df.columns]
    )

    #join with sales group on group_id
    tagged_logs_df = tagged_logs_df.join(sales_group_df, tagged_logs_df.group_id == sales_group_df.group_id, "left").select(
        tagged_logs_df["*"], *[col for col in sales_group_df.columns if col not in tagged_logs_df.columns]
    )

    return tagged_logs_df

  




# COMMAND ----------

# DBTITLE 1,TEST: get untagged logs
current_year = 2025

#current_month = datetime.now().month
current_month = 11

df = get_untagged_logs_by_group_and_month('PLT_NA_GOV', current_year, current_month)
print(df.count())

df_all = get_untagged_logs_by_month(current_year, current_month)
display(df_all.groupBy("group_id").count())
print(df_all.count())



# COMMAND ----------

# DBTITLE 1,TEST:  get question
question_id = 4

question = get_question(question_id)
#print(question)

#examples = get_truth_examples_by_question(question_id)

tp_examples = get_validated_examples_by_question(question_id, 1)
fp_examples = get_validated_examples_by_question(question_id, 0)

prompt = prepare_prompt(question, tp_examples, fp_examples)
print(prompt)



# COMMAND ----------

# DBTITLE 1,TEST: answer question

#llm_model = "databricks-llama-4-maverick"
#llm_model = "databricks-claude-sonnet-4-5"
llm_model = "databricks-meta-llama-3-3-70b-instruct"
#llm_model = "databricks-gpt-oss-20b"

########################################
question_id = 1
group_id  = 'PLT_DIST_MIDWEST'
current_year = 2025
current_month = 12
########################################

extended_logs_df = get_untagged_logs_by_group_and_month(group_id, current_year, current_month)

# Randomly select some rows
from pyspark.sql.functions import rand
extended_logs_df = extended_logs_df.orderBy(rand(100)).limit(20)

print(f"There are: {extended_logs_df.count()} logs")

question = get_question(question_id)

tp_examples = get_validated_examples_by_question(question_id, 1)
fp_examples = get_validated_examples_by_question(question_id, 0)

prompt = prepare_prompt(question, tp_examples, fp_examples)

print(prompt)

#answer_df = answer_question(question_id, extended_logs_df, llm_model)[0]
answer_df = answer_question_mlflow(question_id, extended_logs_df, llm_model)[0]

display(answer_df.select("Outcome__c", "answer") )

# COMMAND ----------

# DBTITLE 1,TEST: create df with newly tagged logs
from pyspark.sql.functions import weekofyear, col

logs_df = spark.table("tires_it_crm_dev.poc_ai_log_analysis.poc_ai_event_logs_cleaned")
logs_with_week = logs_df.withColumn("week_of_month", weekofyear(col("Start_Date__c")))
new_tagged_logs_id_list = [row.Id for row in logs_with_week.filter(col("week_of_month") == 43).select("Id").distinct().collect()]


new_tagged_df  = create_newly_tagged_logs_table(new_tagged_logs_id_list)
new_tagged_df.write.mode("append").format("delta").saveAsTable(f"{CATALOG_POC}.{DB_POC_FINAL}.{TAGGED_LOGS_TBL}")
display(new_tagged_df)


# COMMAND ----------

# DBTITLE 1,PIPELINE: ANSWER QUESTIONS
from databricks.vector_search.client import VectorSearchClient


#llm_model = "databricks-llama-4-maverick"
#llm_model = "databricks-claude-sonnet-4-5"
llm_model = "databricks-meta-llama-3-3-70b-instruct"
#llm_model = "databricks-gpt-oss-20b"

##############################################
current_year = 2026
current_month = 1
current_week = 1
#current_month = datetime.now().month
##############################################

questions_df = spark.read.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{QUESTIONS_TBL}")
n_questions = questions_df.count()

print("============================================")
print(f"Processing week {current_week}")
extended_logs_df = get_untagged_logs_by_week(current_year, current_week)
print(f"----------------------count of new untagged logs in this week: {extended_logs_df.count()} ")


if extended_logs_df.count() != 0:

    for question_id in range(1, n_questions+1):

        print(f"---------------> Processing question {question_id}")
        tic = time.time()
        answer_df, long_prompt = answer_question(question_id, extended_logs_df, llm_model)
        
        non_empty_answer_df = answer_df.filter(answer_df.answer.isNotNull() & (answer_df.answer != ""))
        print(f" ----------------------- count of non-null answers: {non_empty_answer_df.count()} ")

        answer_df.write.mode("append").saveAsTable(f"{CATALOG_POC}.{DB_POC_FINAL}.{ANSWERS_TBL}")

        toc = time.time()
        print(f" ------------------------------- data saved, time elapsed: {toc-tic} seconds ")


    # mark logs as tagged
    print(" ----------> *** marking logs as tagged ")
    logs_id_row_list = extended_logs_df.select("Id").collect()
    logs_id_list = [row.Id for row in logs_id_row_list]
    n_new_tagged_logs = mark_logs_as_tagged(logs_id_list)
    print(f" ----------> *** marked {n_new_tagged_logs} new logs as tagged.")

    # join answers with logs and other tables and save
    tagged_logs_df = create_newly_tagged_logs_table(logs_id_list)

    if tagged_logs_df.count() != 0:
    
        print(f" ----------> *** There are: {tagged_logs_df.count()} newly tagged logs to be saved")
        #print(tagged_logs_df.columns) 

        tagged_logs_df.write.mode("append").format("delta").saveAsTable(f"{CATALOG_POC}.{DB_POC_FINAL}.{TAGGED_LOGS_TBL}")
        print(f" ----------> *** Saved tagged logs")


print("####### DONE ###########")

# COMMAND ----------

# DBTITLE 1,CHECKS
from pyspark.sql.functions import count, countDistinct

"""
This table must have only unique Ids. Both counts must be the same.
"""

df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{TAGGED_LOGS_TBL}")
counts = df.agg(
    count("*").alias("total_records"),
    countDistinct("Id").alias("unique_ids")
)
display(counts)

# COMMAND ----------

# DBTITLE 1,CHECKS
from pyspark.sql.functions import col, count

"""
Examples of duplicates in the table.
"""

df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{TAGGED_LOGS_TBL}")
duplicates = (
    df.groupBy("Id")
      .agg(count("*").alias("count"))
      .filter(col("count") > 1)
      .limit(2)
)

duplicate_ids = [row["Id"] for row in duplicates.collect()]

examples = df.filter(col("Id").isin(duplicate_ids))
display(examples)

# COMMAND ----------

# DBTITLE 1,CHECKS
"""
* IMPORTANT ACTION: De-duplicate the tagged logs table.
"""

table_name = f"{CATALOG_POC}.{DB_POC_FINAL}.{TAGGED_LOGS_TBL}"
primary_key = ["Id"]


df = spark.table(table_name)
df_dedup = df.dropDuplicates(primary_key)
df_dedup.write.format("delta").mode("overwrite").option("overwriteSchema","true") \
    .saveAsTable(table_name)


# COMMAND ----------

# DBTITLE 1,CHECKS
"""
The count by group and week of year
"""

df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{TAGGED_LOGS_TBL}")
result = df.groupBy("Product_Group", "year", "week_of_year").count()
result = result.orderBy("Product_Group", "year", "week_of_year")
display(result)

print(f"Total number of records in the table: {df.count()}")    

# COMMAND ----------

from pyspark.sql.functions import substring

"""
The count of cleaned logs by week and product group must be greater than the tagged counts 
"""


df = spark.table(f"{CATALOG_POC}.{DB_POC_FINAL}.{CLEANED_LOGS_TBL}")

result = df.groupBy(substring("group_id", 1, 2).alias("group_prefix"), "week_of_year").count().orderBy("group_prefix", "week_of_year")

display(result)

# COMMAND ----------

# DBTITLE 1,CHECKS
from pyspark.sql.functions import count, countDistinct

"""
The number of total records in the questions-answers table must be 10 times the number of unique Ids.
"""

table_name = f"{CATALOG_POC}.{DB_POC_FINAL}.{QUESTIONS_ANSWERED_TBL}"

df = spark.table(table_name)
counts = df.agg(
    count("*").alias("total_records"),
    countDistinct("Id").alias("unique_ids")
)
display(counts)

# COMMAND ----------

# DBTITLE 1,CHECKS
from pyspark.sql.functions import col, countDistinct

"""
The number of unique Ids tagged in the tracking table must match with the tagged logs table
"""

table_name = f"{CATALOG_POC}.{DB_POC_FINAL}.{EVENTLOGS_TRACKING_TBL}"

df = spark.table(table_name)
result = df.filter(col("tagged") == True).agg(countDistinct("Id").alias("unique_tagged_ids"))
display(result)

# COMMAND ----------

# DBTITLE 1,CHECKS
from databricks.vector_search.client import VectorSearchClient

"""
The indexed row count must be the same as the number of unique Ids in the table TAGGED_LOGS_TBL
"""

vsc = VectorSearchClient()
vs_index_fullname = f"{CATALOG_POC}.{DB_POC_FINAL}.{LOGS_VS_INDEX}"

# Example: Managed index
index = vsc.get_index(VECTOR_SEARCH_ENDPOINT_NAME, vs_index_fullname)

# Get metadata, which includes record count
info = index.describe()
print(info)
