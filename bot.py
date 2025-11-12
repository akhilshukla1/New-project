import json
import logging
import os
import time
import asyncio
import random
from datetime import datetime, timedelta
from typing import List, Dict, Any, Tuple

# Third-party imports
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nltk
import pandas as pd
import requests
import telegram
import yfinance as yf
from newsapi import NewsApiClient
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from pytrends.request import TrendReq

# --- Configuration & Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("bot.log"),
        logging.StreamHandler()
    ]
)

def setup_nltk():
    """Ensure necessary NLTK data is downloaded."""
    try:
        # This line will raise a LookupError if the resource is not found.
        nltk.data.find('sentiment/vader_lexicon.zip')
    except LookupError:
        # We catch the LookupError and then download the resource.
        logging.info("Downloading NLTK 'vader_lexicon' for sentiment analysis...")
        nltk.download('vader_lexicon')
        logging.info("Download complete.")

def load_json_file(filename: str) -> Dict[str, Any]:
    """Loads and validates a JSON file."""
    try:
        with open(filename, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        logging.error(f"FATAL: File '{filename}' not found.")
        exit()
    except json.JSONDecodeError:
        logging.error(f"FATAL: Could not decode JSON from '{filename}'. Check for syntax errors.")
        exit()

# --- Data Fetching & Analysis Functions ---

def fetch_google_trends(keywords: List[str], timeframe: str, geo: str, sleep_time: int) -> pd.DataFrame:
    """Fetches and averages Google Trends data for a list of keywords."""
    pytrends = TrendReq(hl='en-US', tz=330, timeout=(10, 25))
    interest_over_time_df = pd.DataFrame()

    for keyword in keywords:
        try:
            pytrends.build_payload([keyword], cat=0, timeframe=timeframe, geo=geo, gprop='')
            df = pytrends.interest_over_time()
            if not df.empty and keyword in df.columns:
                interest_over_time_df = interest_over_time_df.join(df[[keyword]], how='outer', rsuffix=f'_{keyword}')
            logging.info(f"Successfully fetched Google Trends for keyword: '{keyword}'")
        except Exception as e:
            if "response" in str(e).lower() and "code 429" in str(e).lower():
                logging.warning(f"Rate limit hit for '{keyword}'. Waiting for 60 seconds.")
                time.sleep(60)
            else:
                logging.warning(f"Could not fetch trends for keyword '{keyword}'. Error: {e}. Skipping.")
        time.sleep(sleep_time)

    if not interest_over_time_df.empty:
        interest_over_time_df['mean_interest'] = interest_over_time_df.mean(axis=1)
        return interest_over_time_df[['mean_interest']]

    return pd.DataFrame()

def fetch_stock_data(ticker: str) -> pd.DataFrame:
    """Fetches historical stock data from Yahoo Finance for the last 90 days."""
    try:
        stock = yf.Ticker(ticker)
        start_date = (datetime.now() - timedelta(days=90)).strftime('%Y-%m-%d')
        hist = stock.history(start=start_date)
        if hist.empty:
            logging.warning(f"No history found for ticker: {ticker}")
            return pd.DataFrame()
        logging.info(f"Successfully fetched yfinance data for ticker: {ticker}")
        return hist
    except Exception as e:
        logging.error(f"Error fetching yfinance data for {ticker}: {e}")
        return pd.DataFrame()

def get_news_and_sentiment(api_key: str, search_term: str) -> Tuple[str, float, List[Tuple[str, str]]]:
    """Fetches news, calculates sentiment, and returns results."""
    try:
        newsapi = NewsApiClient(api_key=api_key)
        to_date = datetime.now()
        from_date = to_date - timedelta(days=1)
        
        articles = newsapi.get_everything(
            q=search_term,
            language='en',
            from_param=from_date.strftime('%Y-%m-%dT%H:%M:%S'),
            to=to_date.strftime('%Y-%m-%dT%H:%M:%S'),
            sort_by='publishedAt',
            page_size=10
        )

        if not articles['articles']:
            logging.info(f"No news articles found for '{search_term}' in the last 24 hours.")
            return "Neutral", 0.0, []

        sia = SentimentIntensityAnalyzer()
        total_compound_score = 0
        headlines_with_time = []

        for article in articles['articles']:
            title = article.get('title', '')
            if title:
                utc_time = datetime.fromisoformat(article['publishedAt'].replace('Z', '+00:00'))
                ist_time = utc_time + timedelta(hours=5, minutes=30)
                time_str = ist_time.strftime('%I:%M %p IST')
                
                sentiment_score = sia.polarity_scores(title)['compound']
                total_compound_score += sentiment_score
                headlines_with_time.append((title, time_str))

        avg_score = total_compound_score / len(articles['articles'])
        sentiment = "Positive" if avg_score >= 0.05 else "Negative" if avg_score <= -0.05 else "Neutral"
        
        logging.info(f"Sentiment for '{search_term}': {sentiment} (Score: {avg_score:.2f})")
        return sentiment, avg_score, headlines_with_time

    except Exception as e:
        logging.error(f"Error fetching or analyzing news for '{search_term}': {e}")
        return "Neutral", 0.0, []

def get_perplexity_summary(api_key: str, stock_name: str, headlines: List[Tuple[str, str]]) -> str:
    """Gets a summary and sentiment analysis from Perplexity AI."""
    if not headlines: return "No headlines available to analyze."

    url = "https://api.perplexity.ai/chat/completions"
    headline_text = "\n".join([f"- {h[0]}" for h in headlines])

    prompt = (
        f"You are a concise financial analyst for the Indian stock market. "
        f"Analyze the following recent news headlines for the company '{stock_name}'.\n\n"
        f"Headlines:\n{headline_text}\n\n"
        f"Based *only* on these headlines, provide a brief, one-sentence summary of the overall sentiment "
        f"and then list the key bullish (positive) and bearish (negative) points in bullet form. "
        f"If there are no clear points for either, state that. Do not use formatting like bold or italics."
    )
    
    payload = {"model": "llama-3-sonar-large-32k-online", "messages": [{"role": "user", "content": prompt}]}
    headers = {"accept": "application/json", "content-type": "application/json", "authorization": f"Bearer {api_key}"}

    try:
        response = requests.post(url, json=payload, headers=headers)
        response.raise_for_status()
        summary = response.json()['choices'][0]['message']['content']
        logging.info(f"Successfully received summary from Perplexity for {stock_name}")
        return summary.strip()
    except requests.exceptions.RequestException as e:
        logging.error(f"Error calling Perplexity API for {stock_name}: {e}")
        return "Could not get an AI summary at this time."

def merge_data(trends_df: pd.DataFrame, stock_df: pd.DataFrame) -> pd.DataFrame:
    """Merges, resamples, and cleans trends and stock data."""
    if trends_df.empty or stock_df.empty: return pd.DataFrame()
    
    # Ensure consistent timezone (UTC)
    if trends_df.index.tz is None: trends_df.index = trends_df.index.tz_localize('UTC')
    if stock_df.index.tz is None: stock_df.index = stock_df.index.tz_localize('UTC')
    else: stock_df.index = stock_df.index.tz_convert('UTC')
    
    # Resample to daily frequency
    trends_df = trends_df.resample('D').mean()
    stock_df = stock_df.resample('D').ffill()
    
    combined_df = pd.merge(trends_df, stock_df[['Close']], left_index=True, right_index=True, how='inner')
    combined_df.dropna(inplace=True)
    return combined_df

def check_for_spike(df: pd.DataFrame, baseline_days: int, spike_threshold: float) -> Tuple[bool, float]:
    """Checks if the latest interest value is a spike compared to a baseline average."""
    if df.empty or len(df) < baseline_days:
        logging.warning(f"Not enough data for spike check (Need {baseline_days}, have {len(df)})")
        return False, 0.0
    
    baseline_avg = df['mean_interest'].iloc[:-1].rolling(window=baseline_days, min_periods=1).mean().iloc[-1]
    latest_interest = df['mean_interest'].iloc[-1]
    
    if baseline_avg == 0: return latest_interest > 0, 1000.0 # Avoid division by zero
    
    increase = ((latest_interest - baseline_avg) / baseline_avg) * 100
    logging.info(f"[{df.index.name}] Latest interest: {latest_interest:.2f}, Baseline ({baseline_days}-day): {baseline_avg:.2f}, Change: {increase:.2f}%")
    return increase > spike_threshold, increase

# --- Output & Messaging Functions ---

def create_plot(df: pd.DataFrame, ticker: str, timeframe: str, plot_dir: str) -> str:
    """Creates and saves a dual-axis plot of trend vs. stock price."""
    os.makedirs(plot_dir, exist_ok=True)
    
    fig, ax1 = plt.subplots(figsize=(12, 7))
    
    # Plot Google Trends
    color = 'tab:blue'
    ax1.set_xlabel(f'Date (Timeframe: {timeframe})')
    ax1.set_ylabel('Google Search Interest', color=color)
    ax1.plot(df.index, df['mean_interest'], color=color)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='--', linewidth=0.5)
    
    # Plot Stock Price on second Y-axis
    ax2 = ax1.twinx()
    color = 'tab:green'
    ax2.set_ylabel('Stock Price (INR)', color=color)
    ax2.plot(df.index, df['Close'], color=color)
    ax2.tick_params(axis='y', labelcolor=color)
    
    plt.title(f'Google Search Trend vs. Stock Price for {ticker}')
    fig.tight_layout()
    plot_path = os.path.join(plot_dir, f"{ticker}_trend.png")
    plt.savefig(plot_path)
    plt.close(fig)
    logging.info(f"Plot saved to {plot_path}")
    return plot_path

def _build_alert_message(ticker, increase, baseline, sentiment, score, ai_summary, headlines, latest_price) -> str:
    """Constructs the final alert message string."""
    sentiment_emoji = "🟢" if sentiment == "Positive" else "🔴" if sentiment == "Negative" else "⚪️"
    
    message = (
        f"📈 *Retail Trend Alert for {ticker}*\n\n"
        f"Google search interest has spiked by *{increase:.0f}%* over the {baseline}-day average.\n\n"
        f"📰 *Recent News Sentiment: {sentiment_emoji} {sentiment}* (Score: {score:.2f})\n"
    )
    
    if ai_summary:
        message += f"\n🧠 *AI Analyst Summary:*\n_{ai_summary}_\n"
    
    if headlines:
        message += "\n*Recent Top Headlines:*\n"
        for h, pub_time in headlines[:3]:  # Show top 3
            message += f"- {pub_time}: _{h}_\n"
            
    message += f"\nLatest Price: ₹{latest_price:.2f}"
    return message

async def send_telegram_alert(bot_token: str, chat_id: str, message: str, photo_path: str):
    """Sends a photo and caption to a Telegram chat."""
    try:
        bot = telegram.Bot(token=bot_token)
        with open(photo_path, 'rb') as photo_file:
            await bot.send_photo(chat_id=chat_id, photo=photo_file, caption=message, parse_mode='Markdown')
        logging.info(f"Telegram alert sent successfully to chat ID {chat_id}.")
    except Exception as e:
        logging.error(f"Failed to send Telegram alert: {e}")

# --- Main Worker & Application Logic ---

async def process_one_stock(ticker: str, keywords: List[str], config: Dict, semaphore: asyncio.Semaphore):
    """The complete workflow for processing a single stock."""
    await asyncio.sleep(random.uniform(0, 2))  # Stagger initial requests
    async with semaphore:
        logging.info(f"--- Starting processing for: {ticker} ---")
        
        # Fetch data concurrently
        trends_task = asyncio.to_thread(fetch_google_trends, keywords, config["GOOGLE_TRENDS_TIMEFRAME"], config["GOOGLE_TRENDS_GEO"], config.get("TIME_BETWEEN_TRENDS_REQUESTS_SECONDS", 8))
        stock_task = asyncio.to_thread(fetch_stock_data, ticker)
        trends_df, stock_df = await asyncio.gather(trends_task, stock_task)
        
        if trends_df.empty: return logging.warning(f"No Google Trends data for {ticker}. Aborting.")
        if stock_df.empty: return logging.warning(f"No stock data for {ticker}. Aborting.")

        combined_df = merge_data(trends_df, stock_df)
        if combined_df.empty: return logging.warning(f"Could not merge data for {ticker}. Aborting.")
        combined_df.index.name = ticker

        checks = {
            7: config.get("TREND_SPIKE_PERCENTAGE_THRESHOLD_7DAY"),
            30: config.get("TREND_SPIKE_PERCENTAGE_THRESHOLD_30DAY")
        }

        for baseline_days, threshold in checks.items():
            if threshold is None: continue
            
            is_spike, percentage_increase = check_for_spike(combined_df, baseline_days, threshold)
            
            if is_spike:
                logging.info(f"Spike detected for {ticker} on {baseline_days}-day baseline! Increase: {percentage_increase:.2f}%")
                
                # Fetch News and AI Summary
                sentiment, score, headlines, ai_summary = "Neutral", 0.0, [], ""
                if config.get("NEWS_API_KEY"):
                    search_term = f'"{keywords[0]}" India'
                    sentiment, score, headlines = await asyncio.to_thread(get_news_and_sentiment, config["NEWS_API_KEY"], search_term)
                    
                    if config.get("PERPLEXITY_API_KEY") and headlines:
                        stock_name = keywords[0]
                        ai_summary = await asyncio.to_thread(get_perplexity_summary, config["PERPLEXITY_API_KEY"], stock_name, headlines)
                
                # Create plot and send alert
                plot_path = await asyncio.to_thread(create_plot, combined_df, ticker, config["GOOGLE_TRENDS_TIMEFRAME"], config.get("PLOTS_DIR", "plots"))
                
                message = _build_alert_message(
                    ticker, percentage_increase, baseline_days, sentiment, score, 
                    ai_summary, headlines, combined_df['Close'].iloc[-1]
                )
                
                await send_telegram_alert(config["TELEGRAM_BOT_TOKEN"], config["TELEGRAM_CHAT_ID"], message, plot_path)
                
                try:
                    os.remove(plot_path)
                except OSError as e:
                    logging.error(f"Error removing plot file {plot_path}: {e}")
                
                break # Stop checking other baselines once an alert is sent
        else: # This 'else' belongs to the 'for' loop
            logging.info(f"No significant spike for {ticker}.")

        logging.info(f"--- Finished processing {ticker} ---\n")

async def main():
    """Main function to initialize and run the bot."""
    logging.info("Starting stock trend analysis bot...")
    setup_nltk()
    
    config = load_json_file("config.json")
    keywords_data = load_json_file("keywords.json")

    # Validate essential configuration
    if not all(k in config for k in ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"]):
        return logging.error("FATAL: Telegram credentials missing from config.json.")
    if not config.get("NEWS_API_KEY"):
        logging.warning("WARNING: NEWS_API_KEY not found. Sentiment analysis will be disabled.")
    if not config.get("PERPLEXITY_API_KEY"):
        logging.warning("WARNING: PERPLEXITY_API_KEY not found. AI summary will be disabled.")
    
    # Use a semaphore to limit concurrent network requests
    concurrency_limit = config.get("CONCURRENT_TASKS", 2)
    semaphore = asyncio.Semaphore(concurrency_limit)
    
    tasks = [
        asyncio.create_task(process_one_stock(ticker, kw, config, semaphore))
        for ticker, kw in keywords_data.items()
    ]
    
    await asyncio.gather(*tasks)
    logging.info("Bot has finished its run.")

if __name__ == "__main__":
    asyncio.run(main())