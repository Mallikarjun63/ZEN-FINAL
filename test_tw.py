import tweepy
import config
import logging
import asyncio

logging.basicConfig(level=logging.DEBUG)

client = tweepy.Client(bearer_token=config.TWITTER_BEARER_TOKEN)

try:
    print("Testing Twitter Bearer Token:", config.TWITTER_BEARER_TOKEN[:15], "...")
    resp = client.search_recent_tweets(query="passport apply", max_results=10)
    print("SUCCESS! Found tweets:", len(resp.data) if resp.data else 0)
except Exception as e:
    print("TWITTER API ERROR:", e)
