import os
import time
import pandas as pd
import numpy as np
import yfinance as yf
import requests
from datetime import datetime

# --- CONFIGURACIÓN ---

# Clave de la API de Financial Modeling Prep (necesaria para datos recientes)
FMP_API_KEY = "TU_API_KEY_AQUI" 

# Configuración de fechas y límites
ANIO_INICIO = 2006
ANIO_FIN = 2025
MAX_EMPRESAS = 1000  # Pon None para descargar todas, o un número (ej. 50) para pruebas rápidas

# Nombres de archivos
ARCHIVO_KAGGLE = "stock_data_kaggle.csv" # El archivo que bajas de Kaggle
ARCHIVO_SALIDA = "dataset_financiero_completo.csv"

def cargar_datos_base():
    """
    Carga el archivo CSV base descargado de Kaggle.
    Si no existe, avisa al usuario.
    """
    print("--- Paso 1: Cargando datos históricos de Kaggle ---")
    
    if not os.path.exists(ARCHIVO_KAGGLE):
        print(f"Error: No se encuentra el archivo '{ARCHIVO_KAGGLE}'.")
        print("Por favor, descarga 'Historical SEC 10-Q Filings' de Kaggle,")
        print("renombras el archivo csv y ponlo en esta misma carpeta.")
        return None
    
    df = pd.read_csv(ARCHIVO_KAGGLE)
    
    # Estandarizamos el nombre de la columna del ticker
    if 'stock' in df.columns:
        df = df.rename(columns={'stock': 'Ticker'})
        
    print(f"Datos cargados correctamente: {len(df)} registros.")
    return df

def obtener_datos_fmp(ticker, api_key):
    """
    Consulta la API de FMP para obtener Balance, Income y Cashflow.
    """
    base_url = "https://financialmodelingprep.com/api/v3"
    datos_completos = {}
    
    try:
        # Hacemos 3 peticiones: Income, Balance y Cashflow
        endpoints = ['income-statement', 'balance-sheet-statement', 'cash-flow-statement']
        keys_map = {'income-statement': 'income', 'balance-sheet-statement': 'balance', 'cash-flow-statement': 'cashflow'}
        
        for endpoint in endpoints:
            url = f"{base_url}/{endpoint}/{ticker}?period=quarter&limit=20&apikey={api_key}"
            response = requests.get(url, timeout=10)
            
            if response.status_code == 200:
                datos_completos[keys_map[endpoint]] = response.json()
            else:
                return None
            
            # Pequeña pausa para no saturar la API gratuita
            time.sleep(0.25)
            
        return datos_completos

    except Exception as e:
        print(f"Error conectando con API para {ticker}: {e}")
        return None

def procesar_datos_fmp(ticker, datos_raw):
    """
    Convierte el JSON de la API en un formato compatible con Pandas.
    """
    registros = []
    
    if not datos_raw or 'income' not in datos_raw:
        return pd.DataFrame()

    # Iteramos sobre los trimestres disponibles
    lista_income = datos_raw.get('income', [])
    lista_balance = datos_raw.get('balance', [])
    lista_cashflow = datos_raw.get('cashflow', [])
    
    # Asumimos que las listas vienen ordenadas por fecha
    for i in range(len(lista_income)):
        income = lista_income[i]
        # Intentamos emparejar con balance y cashflow por índice (aproximación)
        balance = lista_balance[i] if i < len(lista_balance) else {}
        cashflow = lista_cashflow[i] if i < len(lista_cashflow) else {}
        
        fila = {
            'Ticker': ticker,
            'Date': income.get('date'),
            'Revenue': income.get('revenue'),
            'NetIncome': income.get('netIncome'),
            'EBITDA': income.get('ebitda'),
            'EPS': income.get('eps'),
            'Assets': balance.get('totalAssets'),
            'Liabilities': balance.get('totalLiabilities'),
            'Debt': balance.get('totalDebt'),
            'Cash': balance.get('cashAndCashEquivalents'),
            'FreeCashFlow': cashflow.get('freeCashFlow')
        }
        registros.append(fila)
        
    return pd.DataFrame(registros)

def actualizar_con_api(df_base, api_key):
    """
    Identifica las empresas y descarga sus datos recientes (2021-2025).
    """
    print("\n--- Paso 2: Descargando datos recientes (API) ---")
    
    if api_key == "TU_API_KEY_AQUI":
        print("Aviso: No has configurado la API Key. Saltando este paso.")
        return pd.DataFrame()

    tickers = df_base['Ticker'].unique()
    
    if MAX_EMPRESAS:
        tickers = tickers[:MAX_EMPRESAS]
        
    print(f"Procesando {len(tickers)} empresas. Esto puede tardar unos minutos...")
    
    lista_dfs = []
    
    # Barra de progreso simple
    total = len(tickers)
    for i, ticker in enumerate(tickers):
        if i % 10 == 0:
            print(f"Progreso: {i}/{total} empresas...")
            
        raw_data = obtener_datos_fmp(ticker, api_key)
        if raw_data:
            df_temp = procesar_datos_fmp(ticker, raw_data)
            if not df_temp.empty:
                # Filtramos solo fechas recientes para no duplicar lo de Kaggle
                df_temp['Date'] = pd.to_datetime(df_temp['Date'])
                df_temp = df_temp[df_temp['Date'] >= '2021-01-01']
                lista_dfs.append(df_temp)
    
    if lista_dfs:
        df_reciente = pd.concat(lista_dfs, ignore_index=True)
        print(f"Descarga completada. {len(df_reciente)} nuevas filas obtenidas.")
        return df_reciente
    
    return pd.DataFrame()

def descargar_precios(tickers, inicio, fin):
    """
    Descarga precios de cierre usando yfinance.
    Se hace por lotes para evitar errores de conexión.
    """
    print("\n--- Paso 3: Descargando precios de mercado (Yahoo Finance) ---")
    
    lista_precios = []
    lote_tamano = 100 # Procesamos de 100 en 100
    
    for i in range(0, len(tickers), lote_tamano):
        lote = tickers[i:i + lote_tamano]
        print(f"Descargando lote {i} a {i + len(lote)}...")
        
        try:
            # Descarga masiva optimizada
            datos = yf.download(list(lote), start=inicio, end=fin, group_by='ticker', progress=False, auto_adjust=True)
            
            # Formateamos los datos para que queden en columnas
            # El formato de yfinance multindex es complejo, lo aplanamos:
            if len(lote) > 1:
                stack = datos.stack(level=0).reset_index()
                stack.rename(columns={'level_1': 'Ticker'}, inplace=True)
            else:
                # Caso de una sola empresa
                stack = datos.reset_index()
                stack['Ticker'] = lote[0]
            
            lista_precios.append(stack)
            
        except Exception as e:
            print(f"Error en lote {i}: {e}")
            
    if lista_precios:
        df_final = pd.concat(lista_precios, ignore_index=True)
        # Limpiamos columnas innecesarias si existen
        cols_necesarias = ['Date', 'Ticker', 'Close', 'Volume']
        # Nos aseguramos de mantener solo lo que necesitamos si está disponible
        df_final = df_final[[c for c in df_final.columns if c in cols_necesarias or c in ['High', 'Low']]]
        return df_final
        
    return pd.DataFrame()

def main():
    # 1. Cargar Histórico
    df_kaggle = cargar_datos_base()
    if df_kaggle is None:
        return # Salimos si no hay datos base

    # Filtramos tickers si hay límite
    tickers = df_kaggle['Ticker'].unique()
    if MAX_EMPRESAS:
        tickers = tickers[:MAX_EMPRESAS]
        df_kaggle = df_kaggle[df_kaggle['Ticker'].isin(tickers)]

    # 2. Obtener Recientes
    df_reciente = actualizar_con_api(df_kaggle, FMP_API_KEY)

    # 3. Unir Fundamentales
    print("\n--- Paso 4: Unificando datos fundamentales ---")
    
    # Aseguramos formato fecha
    df_kaggle['Date'] = pd.to_datetime(df_kaggle['date'] if 'date' in df_kaggle.columns else df_kaggle['filing_date'])
    
    if not df_reciente.empty:
        df_fundamentales = pd.concat([df_kaggle, df_reciente], ignore_index=True)
    else:
        df_fundamentales = df_kaggle
        
    # Eliminamos duplicados priorizando el dato más nuevo
    df_fundamentales = df_fundamentales.sort_values('Date')
    df_fundamentales = df_fundamentales.drop_duplicates(subset=['Ticker', 'Date'], keep='last')

    # 4. Obtener Precios y Cruzar
    fecha_inicio = f"{ANIO_INICIO}-01-01"
    fecha_fin = f"{ANIO_FIN}-12-31"
    
    df_precios = descargar_precios(tickers, fecha_inicio, fecha_fin)
    
    if not df_precios.empty:
        print("Cruzando fundamentales con precios...")
        
        # Para cruzar, convertimos fecha a Periodo Trimestral (Quarter)
        # Así unimos el reporte financiero con el precio promedio de ese trimestre
        df_fundamentales['Quarter'] = df_fundamentales['Date'].dt.to_period('Q')
        df_precios['Quarter'] = df_precios['Date'].dt.to_period('Q')
        
        # Agregamos precios por trimestre (sacamos la media del precio y maximo volumen)
        precios_agg = df_precios.groupby(['Ticker', 'Quarter']).agg({
            'Close': 'mean',
            'Volume': 'mean'
        }).reset_index()
        
        # Hacemos el Merge final
        df_final = pd.merge(df_fundamentales, precios_agg, on=['Ticker', 'Quarter'], how='left')
        
        # Limpieza final de columnas auxiliares
        df_final = df_final.drop(columns=['Quarter'])
    else:
        df_final = df_fundamentales
        print("Advertencia: No se han podido descargar precios.")

    # 5. Guardar
    print(f"\n--- Paso 5: Guardando archivo final ---")
    df_final.to_csv(ARCHIVO_SALIDA, index=False)
    
    print(f"Proceso finalizado con éxito.")
    print(f"Archivo guardado en: {os.path.abspath(ARCHIVO_SALIDA)}")
    print(f"Dimensiones del dataset: {df_final.shape}")

if __name__ == "__main__":
    main()