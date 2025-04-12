import logging
import os
from typing import Optional, Dict, Any

# Import config models
from semantiscan.config.models import LLMProviderConfig

# Import provider clients
try:
    import ollama
except ImportError:
    ollama = None
    logging.warning("Ollama library not installed. Ollama LLM provider will not be available. Run 'pip install ollama'")

try:
    from openai import OpenAI, OpenAIError
except ImportError:
    OpenAI = None
    OpenAIError = None
    logging.warning("OpenAI library not installed. OpenAI LLM provider will not be available. Run 'pip install openai'")

logger = logging.getLogger(__name__)

class LLMManager:
    """Manages interaction with different LLM providers."""

    def __init__(self, config: LLMProviderConfig):
        """
        Initializes the LLMManager with configuration for a specific provider.

        Args:
            config: The configuration for the LLM provider to use.
        """
        self.config = config
        self.ollama_client: Optional[ollama.Client] = None
        self.openai_client: Optional[OpenAI] = None
        self._initialize_client()

    def _initialize_client(self):
        """Initializes the appropriate client based on the provider."""
        provider = self.config.provider
        model_name = self.config.model_name

        if provider == "ollama":
            if ollama is None:
                raise RuntimeError("Ollama provider selected, but 'ollama' library is not installed.")
            base_url = self.config.base_url
            logger.info(f"Initializing Ollama client: model='{model_name}', base_url='{base_url}'")
            try:
                self.ollama_client = ollama.Client(host=base_url)
                # Check if the model is available locally
                try:
                     ollama.show(model_name) # Throws exception if model not found
                     logger.info(f"Ollama model '{model_name}' found locally.")
                except ollama.ResponseError as e:
                     logger.warning(f"Ollama model '{model_name}' not found locally (Error: {e}). You may need to run 'ollama pull {model_name}'.")
                     # Decide if this should be a fatal error or just a warning
                     # raise RuntimeError(f"Ollama model '{model_name}' not found.") from e
                logger.info("Successfully initialized Ollama client.")
            except Exception as e:
                logger.error(f"Failed to initialize Ollama client: {e}", exc_info=True)
                raise RuntimeError("Could not initialize Ollama client") from e

        elif provider == "openai":
            if OpenAI is None:
                raise RuntimeError("OpenAI provider selected, but 'openai' library is not installed.")
            api_key_env_var = self.config.api_key_env
            if not api_key_env_var:
                raise ValueError("OpenAI provider requires 'api_key_env' to be set in config.")
            api_key = os.getenv(api_key_env_var)
            if not api_key:
                raise ValueError(f"Environment variable '{api_key_env_var}' for OpenAI API key not found.")

            logger.info(f"Initializing OpenAI client for LLM: '{model_name}'")
            try:
                self.openai_client = OpenAI(api_key=api_key)
                # Optionally ping API
                logger.info("Successfully initialized OpenAI client.")
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI client: {e}", exc_info=True)
                raise RuntimeError("Could not initialize OpenAI client") from e

        else:
            logger.error(f"Unsupported LLM provider: {provider}")
            raise NotImplementedError(f"LLM provider '{provider}' not implemented yet.")

    def generate(self, prompt: str) -> Optional[str]:
        """
        Generates text using the configured LLM based on the provided prompt.

        Args:
            prompt: The input prompt for the LLM.

        Returns:
            The generated text response, or None if generation fails.
        """
        model_name = self.config.model_name
        params = self.config.parameters or {}
        logger.debug(f"Generating text with {self.config.provider} model '{model_name}' using params: {params}")
        logger.debug(f"Prompt:\n------\n{prompt}\n------")


        if self.ollama_client:
            try:
                # Prepare options dictionary from parameters
                options = {}
                if 'temperature' in params: options['temperature'] = params['temperature']
                if 'num_ctx' in params: options['num_ctx'] = params['num_ctx']
                # Add other relevant Ollama options here...

                response = self.ollama_client.generate(
                    model=model_name,
                    prompt=prompt,
                    stream=False, # Get full response at once
                    options=options
                )
                if response and 'response' in response:
                    logger.debug(f"Ollama generation successful.")
                    return response['response'].strip()
                else:
                    logger.error(f"Ollama generation failed. Response: {response}")
                    return None
            except ollama.ResponseError as e:
                 logger.error(f"Ollama API error during generation: {e.error}", exc_info=True)
                 logger.error(f"Ollama status code: {e.status_code}")
                 return None
            except Exception as e:
                logger.error(f"Unexpected error during Ollama generation: {e}", exc_info=True)
                return None

        elif self.openai_client:
            try:
                # Prepare parameters for OpenAI API
                api_params = {}
                if 'temperature' in params: api_params['temperature'] = params['temperature']
                if 'max_tokens' in params: api_params['max_tokens'] = params['max_tokens']
                # Add other relevant OpenAI params...

                # Use chat completion endpoint for newer models
                response = self.openai_client.chat.completions.create(
                    model=model_name,
                    messages=[
                        # {"role": "system", "content": "You are a helpful assistant."}, # Optional system prompt
                        {"role": "user", "content": prompt}
                    ],
                    stream=False,
                    **api_params
                )
                if response.choices and response.choices[0].message and response.choices[0].message.content:
                    logger.debug("OpenAI generation successful.")
                    return response.choices[0].message.content.strip()
                else:
                    logger.error(f"OpenAI generation failed. Response: {response}")
                    return None
            except OpenAIError as e:
                logger.error(f"OpenAI API error during generation: {e}", exc_info=True)
                return None
            except Exception as e:
                logger.error(f"Unexpected error during OpenAI generation: {e}", exc_info=True)
                return None

        else:
            logger.error("No LLM client initialized.")
            return None
