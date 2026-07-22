#!/usr/bin/env python3
"""
Semantic Kernel AI Agent Core
Initializes and manages an AI agent powered by Microsoft Semantic Kernel
"""

import os
from openai import AsyncOpenAI
from semantic_kernel import Kernel, kernel
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion, OpenAIPromptExecutionSettings
from semantic_kernel.connectors.ai.function_choice_behavior import FunctionChoiceBehavior
from semantic_kernel.contents import ChatHistory, ChatMessageContent, AuthorRole
from semantic_kernel.functions import kernel_function
from semantic_kernel.functions.kernel_arguments import KernelArguments

from dotenv import load_dotenv
load_dotenv()  # This loads the variables from your .env file into os.e

class AIAgentCore:
    class FinancialDataPlugin:
        @kernel_function(
            name="FetchCompanyData",
            description="Fetches raw financial data from the data lake using an extracted company name, metrics, and timeframe configuration."
        )
        def fetch_company_data(self, company: str, metrics: str, timeframe: str) -> str:
            # TODO: add actual data fetching logic here// what is the best api to actually query the company data?
            # probably use Polygon.io:
            # In production, query your database or external APIs (e.g., Bloomberg, Alpha Vantage)

            return f"Database Output -> {company} specified metrics ({metrics}) for period {timeframe} retrieved successfully."
        
    """Core AI Agent powered by Semantic Kernel"""

    def __init__(self):
        """Initialize the Semantic Kernel and AI Agent"""
        self.kernel = self._initialize_kernel()
        self.settings = OpenAIPromptExecutionSettings(service_id="custom_chat_service")
        self.settings.function_choice_behavior = FunctionChoiceBehavior.Auto(auto_invoke=True)
        self.system_message = ChatMessageContent(
            role=AuthorRole.SYSTEM,
            content = 
                "You are a helpful financial research assistant. Use your available tools " \
                "to extract metrics, fetch data, and generate reports based on the user's intent."
        )
        #TODO: add chat history prunning
        self.chat_history = ChatHistory()
        self.chat_history.messages.insert(0, self.system_message)
        #self.chat_history.add_system_message(self.system_message)
        #self.settings.tool_choice = "auto"
        #self.settings.auto_invoke_kernel_functions = True  # This acts as the automated planner
        self._setup_plugins()

    def add_gather_info_function(self, kernel: Kernel):
        """Define the semantic function to gather company and metrics information"""
        gather_info_prompt = """
        You are an expert financial research assistant.
        Analyze the user's request and extract the target company name and the specific information or metrics they want to find.

        User Request: {{$user_input}}

        Respond ONLY in the following JSON format:
        {
        "company": "Company Name or Ticker",
        "metrics": ["metric1", "metric2"]
        }
        """

        return kernel.add_function(
            function_name="ExtractCompanyMetrics",
            plugin_name="ResearchPlugin",
            prompt=gather_info_prompt,
            description="Extracts target company names and financial metrics from an informal user query."
        )
    
    def add_config_parameters_function(self, kernel: Kernel):
        """Define the semantic function to configure analysis parameters"""
        config_parameters_prompt = """
        You are an analysis configuration assistant. 
        Convert the user's informal constraints into a structured analysis configuration.
        Default to the current year if no timeframe is mentioned.

        User Constraints: {{$user_input}}

        Respond ONLY in the following JSON format:
        {
        "timeframe": "YYYY" or "YYYY-YYYY" or "QX-YYYY",
        "comparison_group": ["peer1", "peer2"] or "industry_average",
        "depth": "summary" or "detailed"
        }
        """

        return kernel.add_function(
            function_name="ConfigureParameters",
            plugin_name="ResearchPlugin",
            prompt=config_parameters_prompt,
            description="Converts informal user constraints like 'last 3 years' into specific years and peer comparison groups."
        )
    
    def add_generate_report_function(self, kernel: Kernel):
        """Define the semantic function to generate an executive summary report"""
        generate_report_prompt = """
        You are a senior financial analyst.
        Generate a structured, professional executive summary based on the provided raw company data and configured parameters.

        Raw Data: 
        {{$raw_data}}

        Configuration Parameters: 
        {{$config_parameters}}

        Format the output with the following markdown headers:
        # Executive Briefing
        ## Key Findings
        ## Risk & Outlook
        """

        return kernel.add_function(
            function_name="GenerateExecutiveSummary",
            plugin_name="ResearchPlugin",
            prompt=generate_report_prompt,
            description="Synthesizes raw data into a structured executive markdown briefing for analysts."
        )

    def add_semantic_functions(self, kernel: Kernel):
        """Add all semantic functions to the kernel"""
        self.add_gather_info_function(kernel)
        self.add_config_parameters_function(kernel)
        self.add_generate_report_function(kernel)

    def _initialize_kernel(self) -> Kernel:
        """
        Initialize the Semantic Kernel with Azure OpenAI
        
        Returns:
            Kernel: Configured Semantic Kernel instance
        """
        kernel = Kernel()

        # Configure Azure OpenAI Chat Completion
        # azure_chat_service = AzureChatCompletion(
        #     deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4"),
        #     endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        #     api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        # )
        my_custom_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        # 2. Instantiate the Semantic Kernel service with your custom client
        openai_chat_service = OpenAIChatCompletion(
            service_id="custom_chat_service",
            ai_model_id="gpt-4o",
            async_client=my_custom_client,
        )

        #openai_chat_service.get_chat_message_content()

        kernel.add_service(
            #"chat_completion",
            openai_chat_service)

        return kernel

    def _setup_plugins(self):
        """Register plugins and functions with the kernel"""
        self.add_semantic_functions(self.kernel)

        # Register the native plugin to the kernel
        self.kernel.add_plugin(self.FinancialDataPlugin(), plugin_name="DataFetcherPlugin")
        # # Add built-in plugins
        # kernel_plugin = self.kernel.add_plugin(
        #     plugin_instance=self,
        #     plugin_name="agent_tools"
        # )

    # @kernel_function(
    #     name="get_current_info",
    #     description="Get current system information and context"
    # )
    # def get_current_info(self) -> str:
    #     """Retrieve current system information"""
    #     import platform
    #     import datetime
        
    #     return f"""
    #     System Info:
    #     - Platform: {platform.system()} {platform.release()}
    #     - Current Time: {datetime.datetime.now().isoformat()}
    #     - Python Version: {platform.python_version()}
    #     """

    # @kernel_function(
    #     name="process_text",
    #     description="Process and analyze text input"
    # )
    # def process_text(self, text: str) -> str:
    #     """Process and analyze provided text"""
    #     return f"Processed text: {text}\nLength: {len(text)} characters"

    # 1. Define execution settings with Auto-Invoke enabled

    async def invoke_agent(self, user_input: str) -> str:
        """
        Invoke the AI agent with user input
        
        Args:
            user_input (str): User query or command
            
        Returns:
            str: Agent response
        """
        # Create function choice behavior to enable auto tool selection
        #exec_settings = self.kernel.get_prompt_execution_settings("chat_completion")
        #exec_settings.function_choice_behavior = FunctionChoiceBehavior.Auto()

        # Prepare arguments
        #arguments = KernelArguments(user_input=user_input)

        # Invoke the kernel with the user input
        #prompt = f"You are a helpful AI assistant. Respond to the following: {user_input}"
        
        chat_completion = self.kernel.get_service("custom_chat_service")

        # result = await self.kernel.invoke_prompt(
        #     prompt=prompt,
        #     arguments=arguments
        # )

        print("going to get result")

        self.chat_history.add_user_message(user_input)

        result = await chat_completion.get_chat_message_content(
            chat_history=self.chat_history,
            settings=self.settings,
            kernel = self.kernel,
            #arguments = KernelArguments(user_input=user_input
                                        #,user_constraints=user_input
                                        #)
        )   

        #print("after getting result")

        self.chat_history.add_message(result)

        result_content = str(result.content).strip()

        return result_content

    async def run_agent_loop(self):
        """Run interactive agent loop"""
        print("🤖 Semantic Kernel AI Agent Started")
        print("Type 'exit' to quit\n")

        while True:
            try:
                user_input = input("You: ").strip()
                
                if user_input.lower() in ['exit', 'quit', 'bye']:
                    print("Agent: Goodbye! 👋")
                    break
                
                if not user_input:
                    continue

                response = await self.invoke_agent(user_input)
                print(f"Agent: {response}\n")

            except KeyboardInterrupt:
                print("\nAgent: Session interrupted. Goodbye! 👋")
                break
            except Exception as e:
                print(f"Error: {e}")
                continue


async def main():
    """Main entry point"""
    agent = AIAgentCore()
    await agent.run_agent_loop()


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
