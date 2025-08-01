import pandas as pd
import psycopg2
import matplotlib.pyplot as plt
import pmdarima as pm
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from datetime import datetime, timedelta
import calendar
import requests
from bs4 import BeautifulSoup
import re
from sqlalchemy import create_engine


def scraping_price_supplies(supply):
    try:
        response = requests.get(f"https://inklife.ru/search/?query={supply}")
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        price_element = soup.find('span', class_='v-products-list__price')
        price_element = str(price_element)
        price_str = re.search(r'\d+', price_element.replace(" ", "")).group()
        price = int(price_str)
        print(f"Цена РМ ({supply}) составляет: {price}")
        return price
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
        return 0


def scraping_price_paper():
    try:
        response = requests.get(f"https://www.citilink.ru/product/bumaga-svetocopy-classic-a4-ofisnaya-500l-80g-m2-belyi-pokrytie-matovo-817671/properties/")
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        price_element = soup.find('span', class_='e1j9birj0 e106ikdt0 app-catalog-8hy98m e1gjr6xo0')
        price_element = str(price_element)
        price_str = re.search(r'>([\d ]+)<', price_element.replace(" ", "")).group()
        price_str = re.search(r'\d+', price_str).group()
        price = float(price_str)
        price_list = price / 2500
        print(f"Стоимость одного листа бумаги: {price_list}")
        return price_list
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
        return 0


engine = create_engine('postgresql://postgres:123@localhost:5432/monitoring')

with psycopg2.connect(dbname='monitoring', user='postgres',
                      password='123', host='localhost', port='5432') as conn:
    with conn.cursor() as cursor:
        sql_request = '''SELECT COUNT(*) FROM printer;'''
        cursor.execute(sql_request)
        qty_printers = cursor.fetchone()[0]

#  ------------------------------------------------------------------------------------------------------------
#  Прогноз страниц печати
#  ------------------------------------------------------------------------------------------------------------
for printer in range(1, qty_printers + 1):
    sql_request = f'''SELECT copies_printing, time_collect AT TIME ZONE 'UTC' AT TIME ZONE 'UTC+7' as time_collect
                        FROM public.forecast_statistics
                        WHERE printer_id = {printer}
                        ORDER BY id ASC;'''
    pages_for_forecast = pd.read_sql_query(sql_request, engine)

    pages_for_forecast.set_index('time_collect', inplace=True)
    date_today = datetime(2025, 1, 1)
    days_in_month = calendar.monthrange(date_today.year, date_today.month)[1]
    new_index = pd.date_range(start=pages_for_forecast.index[-1], periods=days_in_month, freq='D')[1:]
    new_data = pd.DataFrame(index=new_index, columns=pages_for_forecast.columns)
    table_for_general_forecast = pd.concat([pages_for_forecast, new_data])

    fig_size = plt.rcParams["figure.figsize"]
    fig_size[0] = 15
    fig_size[1] = 5
    plt.rcParams["figure.figsize"] = fig_size

    pages_for_forecast.reset_index().plot(x='time_collect', y='copies_printing', kind='line', grid=1)
    plt.show()

    df_decompose_result = seasonal_decompose(pages_for_forecast['copies_printing'], model='additive')
    df_decompose_result.plot()
    plt.show()

    first_date = pages_for_forecast.index[0]
    first_date_datetime = first_date.to_pydatetime()
    first_date_datetime = first_date_datetime.replace(tzinfo=None)
    date_interval_forecast = first_date_datetime - date_today
    percentage_to_subtract = date_interval_forecast.days * 0.85
    train_date = first_date - timedelta(days=percentage_to_subtract)
    test_date = train_date + timedelta(days=1)
    first_date_datetime = first_date_datetime.strftime('%Y-%m-%d')
    date_today = date_today.strftime('%Y-%m-%d')
    train_date = train_date.strftime('%Y-%m-%d')
    test_date = test_date.strftime('%Y-%m-%d')

    print("Все данные для прогноза: ", pages_for_forecast.shape)
    training_date = pages_for_forecast.loc[first_date_datetime:train_date]
    testing_date = pages_for_forecast.loc[test_date:]
    print("Тренировка модели: ", training_date.shape)
    print("Тест модели: ", testing_date.shape)

    adf_test = adfuller(training_date['copies_printing'])
    p_val = adf_test[1]

    if p_val < 0.05:
        print(f"Временной ряд является стационарным. Значение p равно {p_val}")
        modelfit = pm.auto_arima(training_date,
                                 m=7,
                                 d=0,
                                 seasonal=True,
                                 trace=True,
                                 error_action='ignore',
                                 suppress_warnings=True,
                                 stepwise=True)
    else:
        print(f"Временной ряд не является стационарным. Значение p равно {p_val}. Требуется дифференциация.")
        modelfit = pm.auto_arima(training_date,
                                 m=7,
                                 seasonal=True,
                                 trace=True,
                                 error_action='ignore',
                                 suppress_warnings=True,
                                 stepwise=True)

    modelfit.fit(training_date)
    prediction = modelfit.predict(n_periods=testing_date.shape[0])

    prediction_and_inf_validate = pd.DataFrame(prediction, index=testing_date.index, columns=['Prediction'])
    prediction_and_inf_validate = pd.concat([testing_date, prediction_and_inf_validate], axis=1)

    prediction_and_inf_validate.plot()
    plt.show()

    prediction_and_inf_validate['Абсолютная разница'] = (prediction_and_inf_validate['copies_printing'] - prediction_and_inf_validate['Prediction']).abs()
    prediction_and_inf_validate['Относительная разница'] = (prediction_and_inf_validate['copies_printing'] - prediction_and_inf_validate['Prediction']).abs() / prediction_and_inf_validate['Prediction']
    prediction_and_inf_validate.loc['Средняя отн разница'] = pd.Series(prediction_and_inf_validate['Относительная разница'].mean(), index=['Относительная разница'])
    prediction_and_inf_validate.loc['Мин отн разница'] = pd.Series(prediction_and_inf_validate['Относительная разница'].min(), index=['Относительная разница'])
    prediction_and_inf_validate.loc['Макс отн разница'] = pd.Series(prediction_and_inf_validate['Относительная разница'].max(), index=['Относительная разница'])
    print(prediction_and_inf_validate)

    forecast = table_for_general_forecast.filter(items=['copies_printing'])
    train_forecast = forecast.loc[first_date_datetime:train_date]
    test_forecast = forecast.loc[test_date:]
    page_forecast_all = modelfit.predict(n_periods=testing_date.shape[0] + days_in_month)

    mean_rd_diff = prediction_and_inf_validate['Относительная разница'].mean()
    min_rd_diff = prediction_and_inf_validate['Относительная разница'].min()
    max_rd_diff = prediction_and_inf_validate['Относительная разница'].max()
    increasing_diff = (max_rd_diff - min_rd_diff) / testing_date.shape[0]
    for i in range(len(page_forecast_all)):
        act1 = page_forecast_all[i] * (1 + min_rd_diff)
        act2 = page_forecast_all[i] * (1 + mean_rd_diff)
        page_forecast_all[i] = (act1 + act2) / 2
        min_rd_diff += increasing_diff

    print(page_forecast_all)

    forecast_validate_all = pd.DataFrame(page_forecast_all, index=test_forecast.index, columns=['Forecast'])
    forecast_validate_all = pd.concat([test_forecast, forecast_validate_all], axis=1)
    forecast_validate_all = train_forecast._append(forecast_validate_all, sort=True)
    forecast_validate_all.plot()
    plt.show()

    monthly_forecast = page_forecast_all.loc[date_today:]
    last_val_fact = int(pages_for_forecast.iloc[-1])
    monthly_forecast = monthly_forecast.where(monthly_forecast >= last_val_fact, last_val_fact)

    monthly_forecast = monthly_forecast.astype(int)
    monthly_forecast = monthly_forecast.reset_index()

    monthly_forecast.columns = ['forecast_date', 'copies_printing']

    monthly_forecast['daily_pages'] = monthly_forecast['copies_printing'].diff()
    first_val_forecast = int(monthly_forecast['copies_printing'].iloc[0])
    first_dp_forecast = first_val_forecast - last_val_fact
    monthly_forecast['daily_pages'] = monthly_forecast['daily_pages'].fillna(first_dp_forecast)

    with psycopg2.connect(dbname='monitoring', user='postgres',
                          password='123', host='localhost', port='5432') as conn:
        with conn.cursor() as cursor:
            sql_request = f"DELETE FROM public.forecast WHERE printer_id = {printer};"
            cursor.execute(sql_request)
            conn.commit()

    with psycopg2.connect(dbname='monitoring', user='postgres',
                          password='123', host='localhost', port='5432') as conn:
        with conn.cursor() as cursor:
            sql_request = f'''INSERT INTO public.forecast (printer_id, qty_pages, daily_pages, forecast_date)
                                VALUES (%s, %s, %s, %s)'''
            for index, row in monthly_forecast.iterrows():
                cursor.execute(sql_request, (printer, row['copies_printing'], row['daily_pages'], row['forecast_date']))
            conn.commit()
#  ------------------------------------------------------------------------------------------------------------
#  Прогноз даты замены расходных материалов
#  ------------------------------------------------------------------------------------------------------------
for printer in range(1, qty_printers + 1):
    sql_request = f'''SELECT qty_pages, forecast_date AT TIME ZONE 'UTC' AT TIME ZONE 'UTC+7' as forecast_date
                        FROM public.forecast
                        WHERE printer_id = {printer}
                        ORDER BY id ASC ;'''
    forecast = pd.read_sql_query(sql_request, engine)

    with psycopg2.connect(dbname='monitoring', user='postgres',
                          password='123', host='localhost', port='5432') as conn:
        with conn.cursor() as cursor:
            sql_request = f'''SELECT fs.copies_printing
                                FROM public.forecast_statistics fs
                                JOIN public.change_supplies cs ON fs.printer_id = cs.printer_id
                                WHERE fs.time_collect = cs.time_change and fs.printer_id = {printer}
                                ORDER BY cs.time_change DESC LIMIT 1;'''
            cursor.execute(sql_request)
            last_change = cursor.fetchone()[0]

    with psycopg2.connect(dbname='monitoring', user='postgres', password='123', host='localhost', port='5432') as conn:
        with conn.cursor() as cursor:
            sql_request = f"DELETE FROM public.forecast_change_supplies WHERE printer_id = {printer};"
            cursor.execute(sql_request)
            conn.commit()

    name_sup_id = []
    with psycopg2.connect(dbname='monitoring', user='postgres', password='123', host='localhost', port='5432') as conn:
        with conn.cursor() as cursor:
            sql_request = f'''SELECT name_sup_id
                                FROM average_materials_consumption
                                WHERE printer_id = {printer};'''
            cursor.execute(sql_request)
            rows = cursor.fetchall()
            for row in rows:
                name_sup_id.append(row[0])

    for supplies in name_sup_id:
        with psycopg2.connect(dbname='monitoring', user='postgres',
                              password='123', host='localhost', port='5432') as conn:
            with conn.cursor() as cursor:
                sql_request = f'''SELECT consumption FROM public.average_materials_consumption
                                    WHERE printer_id = {printer} and name_sup_id = {supplies}
                                    ORDER BY id ASC;'''
                cursor.execute(sql_request)
                average_supplies = cursor.fetchone()[0]

        last_forecast = forecast.tail(1).iloc[0, 0]
        consumption = list()
        current_change = last_change
        while current_change + average_supplies < last_forecast:
            current_change += average_supplies
            consumption.append(current_change)

        projected_replacement_date = list()
        if not consumption:
            print(f"Для принтера №{printer} нет данных о замене РМ №{supplies}.")
        else:
            for replacement_value in consumption:
                result = forecast[forecast['qty_pages'] >= replacement_value]['forecast_date'].min()
                print(f"Дата замены РМ №{supplies} в принтере №{printer} для значения {replacement_value}: {result}")
                projected_replacement_date.append(result)

        with psycopg2.connect(dbname='monitoring', user='postgres', password='123', host='localhost', port='5432') as conn:
            with conn.cursor() as cursor:
                sql_request = '''INSERT INTO public.forecast_change_supplies (printer_id, name_sup_id, forecast_date)
                                VALUES (%s, %s, %s)'''
                for date in projected_replacement_date:
                    cursor.execute(sql_request, (printer, supplies, date))
                conn.commit()
#  ------------------------------------------------------------------------------------------------------------
#  Прогноз затрат
#  ------------------------------------------------------------------------------------------------------------
numbers_printers = []
with psycopg2.connect(dbname='monitoring', user='postgres', password='123', host='localhost', port='5432') as conn:
    with conn.cursor() as cursor:
        sql_request = f'''SELECT DISTINCT printer_id
                            FROM forecast_change_supplies;'''
        cursor.execute(sql_request)
        rows = cursor.fetchall()
        for row in rows:
            numbers_printers.append(row[0])

dict_cost_sup = dict()
for printer in numbers_printers:
    with psycopg2.connect(dbname='monitoring', user='postgres', password='123', host='localhost', port='5432') as conn:
        with conn.cursor() as cursor:
            sql_request = f'''SELECT s.name, COUNT(f.name_sup_id) AS repetitions
                                FROM forecast_change_supplies f
                                JOIN supplies s ON f.name_sup_id = s.id
                                WHERE f.printer_id = {printer}
                                GROUP BY s.name, f.name_sup_id;'''
            cursor.execute(sql_request)
            info_change_sup = cursor.fetchall()
    supplies_cost = 0
    for i in range(len(info_change_sup)):
        price_sup = scraping_price_supplies(info_change_sup[i][0])
        price = price_sup * info_change_sup[i][1]
        supplies_cost += price
    print(f"Затраты на РМ для принтера № {printer}: {supplies_cost}")
    dict_cost_sup[printer] = supplies_cost

dict_cost_paper = dict()
price_list = scraping_price_paper()
for printer in range(1, qty_printers + 1):
    if printer not in dict_cost_sup:
        dict_cost_sup[printer] = 0

    with psycopg2.connect(dbname='monitoring', user='postgres', password='123', host='localhost', port='5432') as conn:
        with conn.cursor() as cursor:
            sql_request = f'''SELECT SUM(daily_pages) AS total_daily_pages
                                FROM forecast
                                WHERE printer_id = {printer};'''
            cursor.execute(sql_request)
            sum_print_pages = cursor.fetchone()[0]
    paper_cost = price_list * sum_print_pages
    paper_cost_rounded = round(paper_cost, 2)
    print(f"Затраты на бумагу для принтера № {printer}: {paper_cost_rounded}")

    with psycopg2.connect(dbname='monitoring', user='postgres', password='123', host='localhost', port='5432') as conn:
        with conn.cursor() as cursor:
            sql_request = f"DELETE FROM public.maintenance_costs WHERE printer_id = {printer};"
            cursor.execute(sql_request)
            conn.commit()

    with psycopg2.connect(dbname='monitoring', user='postgres', password='123', host='localhost', port='5432') as conn:
        with conn.cursor() as cursor:
            sql_request = '''INSERT INTO public.maintenance_costs (printer_id, paper_cost, supplies_cost)
                                    VALUES (%s, %s, %s)'''
            cursor.execute(sql_request, (printer, paper_cost_rounded, dict_cost_sup[printer]))
            conn.commit()
