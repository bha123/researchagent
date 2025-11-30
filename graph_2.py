from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model
from langgraph.graph import START, StateGraph, MessagesState
from langgraph.prebuilt import tools_condition, ToolNode
import datetime
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_tavily import TavilySearch
from langchain_google_genai import ChatGoogleGenerativeAI
import os

def add(a: int, b: int) -> int:
    """Adds a and b.

    Args:
        a: first int
        b: second int
    """
    return a + b

def multiply(a: int, b: int) -> int:
    """Multiplies a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b

def divide(a: int, b: int) -> float:
    """Divide a and b.

    Args:
        a: first int
        b: second int
    """
    return a / b


def calculate_cagr(beginning_value: float, ending_value: float, num_years: int) -> float:
    """
    Calculates the Compound Annual Growth Rate (CAGR).

    Args:
        beginning_value: The starting value of the investment or metric.
        ending_value: The ending value of the investment or metric.
        num_years: The number of years over which the growth occurred.

    Returns:
        The CAGR as a float (e.g., 0.10 for 10%).
    """
    if beginning_value <= 0 or ending_value < 0 or num_years <= 0:
        raise ValueError("Beginning value must be positive, ending value must be non-negative, and number of years must be positive.")
    
    cagr = ((ending_value / beginning_value) ** (1 / num_years)) - 1
    return round(cagr, 4)

def calculate_yoy_growth(current_value: float, previous_value: float) -> float:
    """
    Calculates the Year-over-Year (YoY) growth rate.

    Args:
        current_value: The value for the current period.
        previous_value: The value for the same period in the previous year.

    Returns:
        The YoY growth rate as a float (e.g., 0.05 for 5%).
    """
    if previous_value == 0:
        raise ValueError("Previous year's value cannot be zero for YoY growth calculation.")
        
    growth_rate = (current_value - previous_value) / previous_value
    return round(growth_rate, 4)

# --- Financial Ratio Functions ---

def calculate_debt_to_equity_ratio(total_debt: float, total_shareholders_equity: float) -> float:
    """
    Calculates the Debt-to-Equity (D/E) ratio.

    Args:
        total_debt: The company's total liabilities.
        total_shareholders_equity: The company's total shareholders' equity.

    Returns:
        The D/E ratio as a float.
    """
    if total_shareholders_equity <= 0:
        raise ValueError("Total shareholders' equity must be positive.")
        
    d_to_e = total_debt / total_shareholders_equity
    return round(d_to_e, 4)

def calculate_current_ratio(current_assets: float, current_liabilities: float) -> float:
    """
    Calculates the Current Ratio (liquidity ratio).

    Args:
        current_assets: The company's current assets.
        current_liabilities: The company's current liabilities.

    Returns:
        The current ratio as a float.
    """
    if current_liabilities <= 0:
        raise ValueError("Current liabilities must be positive.")

    current_ratio = current_assets / current_liabilities
    return round(current_ratio, 4)

def calculate_profit_margin(net_income: float, revenue: float) -> float:
    """
    Calculates the profit margin (net margin).

    Args:
        net_income: The company's net income.
        revenue: The company's total revenue.

    Returns:
        The profit margin as a float (e.g., 0.12 for 12%).
    """
    if revenue <= 0:
        raise ValueError("Revenue must be positive.")
        
    margin = net_income / revenue
    return round(margin, 4)


#current time 
today = datetime.datetime.today().strftime("%D")

# #Tavily search
# tavily_search_tool = TavilySearch(
#     max_results=5,
#     topic="general"
# )



duckduckgo = DuckDuckGoSearchRun()

def duckduckgo_search(query: str) -> str:
    """
    Use this tool to query information for numerical values and factual information
    eg.: gdp of india in 2025
         who is president of united states 
         who got noble prize in 2012
    
    Args:
        query (str): The search query string.
    
    Returns:
        str: The search result text.
    """
    return duckduckgo.run(query)




tools = [add, multiply, divide, calculate_cagr,calculate_yoy_growth,
         calculate_debt_to_equity_ratio, calculate_current_ratio,
         calculate_profit_margin, duckduckgo_search]

# Define LLM with bound tools
#llm = ChatOpenAI(model="gpt-4o")
# llm = init_chat_model(
#    "gemini-2.5-flash"
# )


llm = ChatGoogleGenerativeAI(
    model= "gemini-2.5-flash-lite",
    temperature=1.0,
    max_retries=2,
    #google_api_key=os.getenv('GEMINI_API_KEY'),
    google_api_key=os.getenv('GOOGLE_API_KEY'),
)
llm_with_tools = llm.bind_tools(tools)

# System message
sys_msg = SystemMessage(content="""
You are smart assistant to provide answers provided by users
                        
1.Plan out the steps and implement them for answering a query.
  You can initiate call to tools iteratively if you need information don't ask user.
  
2. Use the tools inorder to carry out the operations mentioned in the plan.
   Inorder to get information from internet using duckduckgo.
3. Iterate if you need further clarity
   If you need values to be needed . kindly iteratively extract the values 
   and use them to calculate the final result.
DONT ASK USER FOR VALUES . EXTRACT THEM YOURSELF USING TOOLS
                        
4. Generate the output based on different sources 
                        
""")

# Node
def assistant(state: MessagesState):
   return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}

# Build graph
builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant",
    # If the latest message (result) from assistant is a tool call -> tools_condition routes to tools
    # If the latest message (result) from assistant is a not a tool call -> tools_condition routes to END
    tools_condition,
)
builder.add_edge("tools", "assistant")

# Compile graph
graph = builder.compile()