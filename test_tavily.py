from dotenv import load_dotenv
load_dotenv()
from core.web_search import web_search
result = web_search("RCB IPL match yesterday result")
print(result)