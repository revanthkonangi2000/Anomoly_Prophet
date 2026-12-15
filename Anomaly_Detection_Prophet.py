# Databricks notebook source
# MAGIC %md ## Anamoly Detection

# COMMAND ----------

# DBTITLE 1,Install required package
# MAGIC %pip install prophet

# COMMAND ----------

# MAGIC %md <b>Imports
# MAGIC
# MAGIC Along with the imports required for the notebook to execute custom transformations, we have to import <b>MLCoreClient</b> from <b>MLCORE_SDK</b>, which provides helper methods to integrate the custom notebook with rest of the Data Prep or Data Prep Deployment flow.

# COMMAND ----------

from utils import utils
from functools import reduce
from pyspark.sql import DataFrame
import seaborn as sns
from sklearn.model_selection import train_test_split
from prophet import Prophet
import pandas as pd
from pyspark.sql import functions as F, types as T
import os
from prophet.serialize import model_to_json, model_from_json
import plotly.express as px
import matplotlib.pyplot as plt
import logging
logger = spark._jvm.org.apache.log4j
logging.getLogger("py4j.java_gateway").setLevel(logging.ERROR)

# COMMAND ----------

# DBTITLE 1,Helper variables
#dbutils
jobrunstr = str(dbutils.widgets.get("job_run_str"))
az_container_name = dbutils.widgets.get("az_container_name")
dev = dbutils.widgets.get("env")
mode = dbutils.widgets.get("mode")
project_id = dbutils.widgets.get("project_id")
version = dbutils.widgets.get("version")
task_key = dbutils.widgets.get("task_key")
batch_size = int(dbutils.widgets.get("batch_size"))

if mode == 'train':
    job_id = jobrunstr.split('/')[0]
    run_id = jobrunstr.split('/')[1]
if mode == 'preview':
    job_id = jobrunstr.split('/')[0]
    run_id = jobrunstr.split('/')[1]

else:
    job_id = jobrunstr
    run_id = dbutils.widgets.get("run_id")

# artifacts path determination
if mode == 'train' or mode == 'preview':
    artifacts_path = f"/dbfs/mnt/{az_container_name}/artifacts/"+ project_id+ "/"+ version+ "/"+ str(job_id)+ "/"+ str(run_id)+ "/"+ str(task_key)+ "/"
    print(artifacts_path)
    os.makedirs(artifacts_path, exist_ok=True)

# COMMAND ----------

# MAGIC %md <b> Reading parent data for the notebook
# MAGIC
# MAGIC <b>read_parent_data</b> is a method which reads the outputs of parent nodes selected for the "Notebook" transformer. <b>df_dict</b> is a dictionary, the keys are the task keys and the values are the dataframes for the respective task keys.
# MAGIC
# MAGIC e.g. If Notebook transformer is a child of task1 and task2, then df_dict will look something like this:
# MAGIC
# MAGIC     {
# MAGIC       "task1": task1_DataFrame,
# MAGIC       "task2": task2_DataFrame
# MAGIC     }

# COMMAND ----------

df_dict = utils.read_parent_data(dbutils,spark)
    
df_final = reduce(DataFrame.unionAll, df_dict.values())

# COMMAND ----------

# MAGIC %md <b> EDA on the resultant data
# MAGIC
# MAGIC We can peform Exploratory Data Analysis on the resultant or source data, if required. The generated plots can be saved using the <b>push_plots_to_mlcore</b> method available in <b>MLCORE_SDK</b>. The generated plots then can be found under the respective Notebook transformer node's plots.

# COMMAND ----------

# DBTITLE 1,Train mode : Train and save the model
# Converting PySpark data into pandas
if mode == 'train' or mode =='preview':
    df = df_final.toPandas()
    df.head()

    features = df[['Air_temperature__K_','Rotational_speed__rpm_','Tool_wear__min_','Torque__Nm_']]
    filtered_df = df[df['Rotational_speed__rpm_'] >1500 ]
    
    prophet_train_df = filtered_df.rename(columns={'Time_stamp': 'ds', 'Process_temperature__K_': 'y'})
    
    #model fit
    model = Prophet()
    for feature in features:
        model.add_regressor(feature, standardize=False)
    model.fit(prophet_train_df)
    with open(f'{artifacts_path}trained_model.json', 'w') as fout:
        fout.write(model_to_json(model))  # Save model

# COMMAND ----------

# DBTITLE 1,Inference Mode: Load the trained model and predict batch wise
#artifacts_path = "/dbfs/mnt/mlcore/artifacts/3a2a87d4e6c2458c8f20c0e5f3551f9a/Anamoly_detection/238444804114726/43878256/43878256/task6/"
artifacts_path = f"/dbfs/mnt/{az_container_name}/artifacts/"+ project_id+ "/"+ version+ "/"+ str(job_id)+ "/"+ str(run_id)+ "/"+ str(task_key)+ "/"
if mode == 'inference':
    print("INFERENCE MODE")
    with open(f'{artifacts_path}trained_model.json', 'r') as fin:
        model = model_from_json(fin.read())  # Load model

    pd_df = df_final.toPandas()
    pd_df['Time_stamp'] = pd.to_datetime(pd_df['Time_stamp'])
    print(batch_size)
    print(len(pd_df))
    if batch_size == len(pd_df):
        filtered_df = pd_df[pd_df['Rotational_speed__rpm_'] >1500 ]
        inference_df = filtered_df.rename(columns={'Time_stamp': 'ds', 'Process_temperature__K_': 'y'})
        inference_predict = model.predict(inference_df)
    
    else:
        start = len(pd_df) - batch_size
        end = len(pd_df)
        print(start,end)
        pd_df = pd_df.sort_values(by = "id")
        df_partition = pd_df.iloc[start:end]
        filtered_df = df_partition[df_partition['Rotational_speed__rpm_'] >1500 ]
        inference_df = filtered_df.rename(columns={'Time_stamp': 'ds', 'Process_temperature__K_': 'y'})
        inference_predict = model.predict(inference_df)
    inference_predict = inference_predict[['ds','yhat_lower','yhat_upper','yhat']]
    inference_predict = inference_predict.rename(columns={'ds': 'Time_stamp'})
    final_df = pd.merge(inference_predict, pd_df, on='Time_stamp', how='inner')
    final_df
    outlier_index = list()
    outliers = list()
    for i in range(final_df.shape[0]):
        actual_value = final_df['Process_temperature__K_'][i]
        if actual_value < final_df['yhat_lower'][i] or actual_value > final_df['yhat_upper'][i]:
            outlier_index += [i]
            outliers.append((final_df.index[i], 1))
        else:
            outliers.append((final_df.index[i], 0))
    df1 = pd.DataFrame(outliers, columns=['Index', 'Y'])
    df1.display()
    Final_df = pd.concat([final_df, df1], axis=1)
    Final_df 

# COMMAND ----------

# DBTITLE 1,Plotting the Anomalies
# Create a Plotly figure
if mode == 'inference':
    fig = px.scatter(Final_df, x='Time_stamp', y='yhat', color='Y',
                     hover_name='Time_stamp',
                     color_continuous_scale=['blue', 'red'],  # Customize colors
                     labels={'yhat': 'Predicted_Process_Temp','Y': 'Anomalies'},
                     title='Anomalies in Predictions')
    
    # Add a line plot connecting the points
    line_trace = px.line(Final_df, x='Time_stamp', y='yhat', line_shape='linear')
    fig.add_trace(line_trace.data[0])
    
    # Customize marker symbols for anomalies
    fig.update_traces(marker=dict(size=20), selector=dict(mode='markers+text'))
    
    # Remove the color bar
    fig.update_layout(coloraxis_showscale=False)
    
    # Show the plot
    fig.show()

# COMMAND ----------

if mode == 'inference':
    utils.push_plots_to_mlcore(dbutils=dbutils,
                               figure_to_save=fig,
                               plot_name="anamoly_detection",
                               lib='plotly',
                               ext='html',
                               folder_name='anomaly_detection',
                               )

# COMMAND ----------

# MAGIC %md <b>Saving Intermediate Results or Checkpoints
# MAGIC
# MAGIC If we want to save some checkpoints or artifacts in DBFS, we can use the method <b>get_fp_checkpoint_path</b>, which gives a safe folder path generated specifically for the ongoing Data Prep or Data Prep Deployment job.

# COMMAND ----------

checkpoint_path = utils.get_fp_checkpoint_path(dbutils)
artifact_path = f"{checkpoint_path}/intermediate_checkpoint"
df_final.write.format('delta').mode('overwrite').option("overwriteSchema", "true").save(artifact_path)
print(f'The artifact has been posted successfully at {artifact_path}')

# COMMAND ----------

# MAGIC %md <b> Saving the result of the Custom Transformation
# MAGIC
# MAGIC The final dataframe can be saved using the method <b>save_result_df_and_exit</b>. The result is stored and passed on to the downstream nodes, if any. Once the data is saved, the notebook exits.

# COMMAND ----------

# Saving resultant data using helper method save_result_df_and_exit
utils.save_dataframe_in_mlcore(df=df_final,
                               markers = {},
                               dbutils=dbutils,
                               spark=spark,
                               primary_keys=[])
