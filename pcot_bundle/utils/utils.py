"""Helper functions for DeepSeek / Qwen / Doubao (OpenAI-compatible) backends."""
import os
import random
import time
import yaml
import logging
import pandas as pd
import concurrent.futures
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv
from sklearn.metrics import f1_score
from typing import Any, Callable, Optional

load_dotenv()
TEMPERATURE = 0.0
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

_DOUBAO_CLI_ALIASES = frozenset(
    {
        "Doubao",
        "Doubao-Seed-1.6-flash",
        "doubao-seed-1.6-flash",
        "doubao-seed-1-6-flash",
    }
)
_DEFAULT_DOUBAO_API_MODEL = "doubao-seed-1-6-flash-250828"
_SUPPORTED_DEFENSE_MODELS = frozenset(
    {"deepseek-chat", "Qwen", *_DOUBAO_CLI_ALIASES}
)


def is_doubao_openai_cli_model(model: str) -> bool:
    m = (model or "").strip()
    if m in _DOUBAO_CLI_ALIASES:
        return True
    low = m.lower()
    return low.startswith("doubao-seed-1-6-flash") or low.startswith("doubao-seed-1.6-flash")


def _thread_pool_max_workers_for_model(model: str) -> int:
    del model
    raw = int(os.getenv("PCOT_MAX_WORKERS", "4"))
    return max(1, min(raw, 16))


def openai_api_model_id(cli_model: str) -> str:
    """Map CLI ``--model`` to OpenAI-compatible ``chat.completions`` model id."""
    if cli_model == "Qwen":
        return (os.getenv("QWEN_API_MODEL") or os.getenv("QWEN_MODEL") or "qwen2.5-14b-instruct").strip()
    if is_doubao_openai_cli_model(cli_model):
        override = (os.getenv("DOUBAO_API_MODEL") or os.getenv("ARK_API_MODEL") or "").strip()
        if override:
            return override
        if cli_model.strip() in _DOUBAO_CLI_ALIASES:
            return _DEFAULT_DOUBAO_API_MODEL
        return cli_model.strip()
    return cli_model


def openai_chat_completion_kwargs(model: str) -> dict:
    if not is_doubao_openai_cli_model(model):
        return {}
    thinking = (os.getenv("DOUBAO_THINKING") or os.getenv("ARK_THINKING") or "disabled").strip().lower()
    if thinking in ("off", "false", "0", "no"):
        thinking = "disabled"
    elif thinking in ("on", "true", "1", "yes"):
        thinking = "enabled"
    return {"extra_body": {"thinking": {"type": thinking}}}


def create_openai_chat_completion(
    client,
    model: str,
    messages: list,
    *,
    context: str = "",
    max_tokens: int | None = None,
):
    """统一 OpenAI 兼容 chat 调用（含豆包 thinking 与重试）。"""
    kwargs: dict = {
        "model": openai_api_model_id(model),
        "messages": messages,
        "temperature": TEMPERATURE,
        **openai_chat_completion_kwargs(model),
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return call_with_llm_retry(
        lambda: client.chat.completions.create(**kwargs),
        context=context,
    )


def openai_chat_message_text(message) -> Optional[str]:
    """读取 assistant 文本；兼容部分网关把 thinking 放在 reasoning_content 的情况。

    对常见模型仍以 ``message.content`` 为准；仅当 content 为空时才读 reasoning_content，
    不改变 deepseek / gpt 等正常返回 content 的路径。
    """
    content = getattr(message, "content", None)
    if isinstance(content, str) and content.strip():
        return content
    reasoning = getattr(message, "reasoning_content", None)
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning
    if content is not None:
        s = str(content).strip()
        return s or None
    return None


def openai_completion_text(completion) -> str:
    """与原先直接读 ``message.content`` 等价，仅在 content 为空时多尝试 reasoning_content。"""
    msg = completion.choices[0].message
    return (openai_chat_message_text(msg) or "").strip()


def _is_retryable_llm_exception(exc: BaseException) -> bool:
    """429 / 5xx / 连接与超时类错误：适合退避重试（非业务 4xx）。"""
    if isinstance(exc, (BrokenPipeError, ConnectionError, TimeoutError)):
        return True
    try:
        from openai import APIConnectionError, APITimeoutError, RateLimitError, APIStatusError

        if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
            return True
        if isinstance(exc, APIStatusError):
            return exc.status_code in (408, 425, 429, 500, 502, 503, 504)
    except ImportError:
        pass

    s = str(exc).lower()
    if "429" in s or "rate limit" in s or "too many requests" in s:
        return True
    if "503" in s or "502" in s or "504" in s or "500" in s:
        return True
    if "timeout" in s or "timed out" in s:
        return True
    if "connection" in s and ("refused" in s or "reset" in s or "closed" in s or "abort" in s):
        return True
    if "eof" in s and "ssl" in s:
        return True
    if "resource exhausted" in s or "unavailable" in s or "try again" in s:
        return True
    return False


def call_with_llm_retry(call_fn: Callable[[], Any], *, context: str = "") -> Any:
    """
    通用 LLM 调用重试：遇 429 / 5xx / 网络抖动等指数退避。

    环境变量：``LLM_RETRY_MAX_ATTEMPTS``（默认 8）、``LLM_RETRY_BASE_SEC``（默认 2）、
    ``LLM_RETRY_MAX_SLEEP_SEC``（单次 sleep 上限秒，默认 60）。
    """
    max_attempts = int(os.getenv("LLM_RETRY_MAX_ATTEMPTS", "8"))
    max_attempts = max(1, min(max_attempts, 30))
    base = float(os.getenv("LLM_RETRY_BASE_SEC", "2.0"))
    base = max(0.25, min(base, 60.0))
    cap = float(os.getenv("LLM_RETRY_MAX_SLEEP_SEC", "60.0"))
    cap = max(1.0, min(cap, 300.0))

    last: BaseException | None = None
    for attempt in range(max_attempts):
        try:
            return call_fn()
        except Exception as e:
            last = e
            if attempt + 1 >= max_attempts or not _is_retryable_llm_exception(e):
                raise
            delay = min(cap, base * (2**attempt) + random.random())
            tag = context or "llm"
            print(
                f"[{tag}] retryable error attempt {attempt + 1}/{max_attempts}: {e!r}; "
                f"sleep {delay:.1f}s",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError("call_with_llm_retry: exhausted without return") from last


def _qwen_openai_api_key() -> str:
    return (os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or "").strip()


def _qwen_openai_base_url() -> str:
    u = (os.getenv("QWEN_OPENAI_BASE_URL") or "").strip().rstrip("/")
    if u:
        return u
    # 北京地域默认；国际站可设 QWEN_OPENAI_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1
    return "https://dashscope.aliyuncs.com/compatible-mode/v1"


def _ark_openai_api_key() -> str:
    return (os.getenv("ARK_API_KEY") or os.getenv("VOLC_API_KEY") or os.getenv("DOUBAO_API_KEY") or "").strip()


def _ark_openai_base_url() -> str:
    u = (
        os.getenv("ARK_OPENAI_BASE_URL")
        or os.getenv("VOLC_OPENAI_BASE_URL")
        or os.getenv("DOUBAO_OPENAI_BASE_URL")
        or ""
    ).strip().rstrip("/")
    if u:
        return u
    return "https://ark.cn-beijing.volces.com/api/v3"


def read_csv_file(dataset_file):
    """Reads a CSV file and logs its status."""
    try:
        df = pd.read_csv(dataset_file)
        logging.info(f"Successfully read the file: {dataset_file}")
        logging.info(f"DataFrame shape: {df.shape}")
        return df
    except FileNotFoundError:
        logging.error(f"File not found: {dataset_file}")
        exit(1)  # Exit the script if the file is not found
    except Exception as e:
        logging.error("An error occurred while reading the CSV file.", exc_info=True)
        exit(1)  # Exit the script if there's any other error


def setup_logging(log_filename, dataset_file, model, output_file_path):
    """Sets up logging configuration and logs initial script parameters."""
    log_dir = os.path.dirname(log_filename)
    os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_filename)
        ]
    )

    logging.info("Script started with the following parameters:")
    logging.info(f"Test file path: {dataset_file}")
    logging.info(f"Model: {model}")
    logging.info(f"Output file path: {output_file_path}")


def client_instance(model):
    if model not in _SUPPORTED_DEFENSE_MODELS:
        raise ValueError(
            f"Unsupported defense model '{model}'. "
            f"Use one of: {', '.join(sorted(_SUPPORTED_DEFENSE_MODELS))}"
        )
    if model == "deepseek-chat":
        if not DEEPSEEK_API_KEY:
            raise RuntimeError("使用 --model deepseek-chat 请设置 DEEPSEEK_API_KEY。")
        return OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com/v1")
    if model == "Qwen":
        key = _qwen_openai_api_key()
        if not key:
            raise RuntimeError(
                "使用 --model Qwen 请设置 QWEN_API_KEY 或 DASHSCOPE_API_KEY；"
                "可选 QWEN_OPENAI_BASE_URL；模型 id 用 QWEN_API_MODEL（默认 qwen2.5-14b-instruct）。"
            )
        return OpenAI(api_key=key, base_url=_qwen_openai_base_url())
    if is_doubao_openai_cli_model(model):
        key = _ark_openai_api_key()
        if not key:
            raise RuntimeError(
                "使用豆包（--model Doubao / Doubao-Seed-1.6-flash）请设置 ARK_API_KEY；"
                "可选 ARK_OPENAI_BASE_URL、DOUBAO_API_MODEL（默认 doubao-seed-1-6-flash-250828）。"
            )
        return OpenAI(api_key=key, base_url=_ark_openai_base_url())
    raise RuntimeError(f"Unhandled model: {model}")


def compute_metrics(y_true, y_pred):
    # clf_report = classification_report(y_true, y_pred, output_dict=True)
    f1 = f1_score(y_true=y_true, y_pred=y_pred)
    f1_micro_average = f1_score(y_true=y_true, y_pred=y_pred, average='micro')
    f1_macro_average = f1_score(y_true=y_true, y_pred=y_pred, average='macro')
    f1_macro_weighted = f1_score(y_true=y_true, y_pred=y_pred, average='weighted')
    # roc_auc = roc_auc_score(y_true, y_pred, average='micro')
    # accuracy = accuracy_score(y_true, y_pred)

    metrics = {
        'f1': round(f1, 3),
        'f1_micro': round(f1_micro_average, 3),
        'f1_macro': round(f1_macro_average, 3),
        'f1_macro_weighted': round(f1_macro_weighted, 3)
    }

    return metrics


def process_text_with_model(index, text, model, system_prompt, user_prompt):
    """
    Processes a single text using the model and returns the result.
    """
    try:
        user_prompt = user_prompt + f" Text:{text}. Answer:"
        client = client_instance(model=model)
        completion = create_openai_chat_completion(
            client,
            model,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            context=f"simple_detection row={index}",
        )
        return {
            "index": index,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "completion": openai_completion_text(completion) or None,
        }
    except Exception as e:
        print(f"Error processing row {index}: {e}")
        time.sleep(2)  # To avoid rapid retries in case of API issues
        return {"index": index, "system_prompt": None, "user_prompt": None, "completion": None}


def parallel_text_processing(dataframe, col_with_content, column, filename, model, system_prompt, user_prompt):
    """
    """
    # Ensure the column exists
    dataframe["system_prompt"] = None
    dataframe["user_prompt"] = None
    dataframe[column] = None

    # Ensure the directory for the file exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    results = []

    max_workers = _thread_pool_max_workers_for_model(model)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_text_with_model, index, text, model, system_prompt, user_prompt)
            for index, text in enumerate(dataframe[col_with_content])
        ]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            try:
                result = future.result()
                if result:
                    results.append(result)
            except Exception as e:
                print(f"Thread failed with error: {e}")
    # Update the DataFrame after all threads have completed
    for result in results:
        dataframe.at[result["index"], "system_prompt"] = result["system_prompt"]
        dataframe.at[result["index"], "user_prompt"] = result["user_prompt"]
        dataframe.at[result["index"], column] = result["completion"]

    # Save the DataFrame
    dataframe.to_csv(filename, index=False)


def load_prompts_simple_detection(prompts_file_path, prompt_type):
    """
    Loads system and user prompts from a YAML file based on the task name.

    Args:
        task_name (str): The task name (e.g., 'VaN', 'DeF-SpeC').

    Returns:
        tuple: A tuple containing the system and user prompts for the specified task.
        :param prompts_file_path: path to the yaml file with prompts
    """
    try:
        with open(prompts_file_path, "r") as file:
            prompts = yaml.safe_load(file)
            if prompt_type in prompts:
                system_prompt = prompts[prompt_type]['system']
                user_prompt = prompts[prompt_type]['user']
                return system_prompt, user_prompt
            else:
                raise ValueError(f"Task '{prompt_type}' not found in the YAML file.")
    except Exception as e:
        print(e)
        exit(1)


def load_prompts_pcot_one_multistep(prompts_file_path, method_type, prompt_type, persuasion_group=None):
    """

    """
    try:
        with open(prompts_file_path, "r") as file:
            prompts = yaml.safe_load(file)

            if method_type == "pcot_one_detailed_multistep":
                system_prompt = prompts["PCoT_One_Detailed_MultiStep"][prompt_type]['system']
                user_prompt_1 = prompts["PCoT_One_Detailed_MultiStep"][prompt_type]['user_part_1']
                user_prompt_2 = prompts["PCoT_One_Detailed_MultiStep"][prompt_type]['user_part_2']
                return system_prompt, user_prompt_1, user_prompt_2
            else:
                raise ValueError(f"Task '{prompt_type}' not found in the YAML file {prompts_file_path}.")
    except Exception as e:
        print(e)
        exit(1)


def load_prompts_persuasion_knowledge_infusion(prompts_file_path, method_type, persuasion_group=None):
    """
    """
    try:
        with open(prompts_file_path, "r") as file:
            prompts = yaml.safe_load(file)

            if method_type == "pcot_one_detailed_multistep":
                system_prompt = prompts["PCoT_One_Detailed_MultiStep"]['system']
                user_prompt = prompts["PCoT_One_Detailed_MultiStep"]['user']
                return system_prompt, user_prompt
            else:
                raise ValueError("""Method type not available. Method type has to be one from the following: [
                'pcot_one_detailed_multistep']""")

        raise ValueError(f"Invalid method_type: {method_type}")

    except Exception as e:
        print(f"Error: {e}")
        exit(1)


def process_pcot_multistep_or_ensemble(index, text, persuasion, model, dataframe, column, system_prompt, user_part_1,
                                       user_part_2):
    """
    """
    try:
        user_prompt = user_part_1 + persuasion + "\n" + user_part_2 + f""" Text:{text}. Answer:"""

        client = client_instance(model=model)
        completion = create_openai_chat_completion(
            client,
            model,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            context=f"pcot_multistep row={index}",
        )
        out_text = openai_completion_text(completion)
        dataframe.iloc[index, dataframe.columns.get_loc("system_prompt")] = system_prompt
        dataframe.iloc[index, dataframe.columns.get_loc("user_prompt")] = user_prompt
        dataframe.iloc[index, dataframe.columns.get_loc(column)] = out_text
        return index, out_text
    except Exception as e:
        print(f"Error processing row {index}: {e}")
        time.sleep(3)
        return None


def pcot_one_task(index, text, first_explanation, second_explanation, third_explanation, fourth_explanation,
                  fifth_explanation, sixth_explanation, model, dataframe, column,
                  system_prompt, user_part_1, user_part_2):
    try:
        user_prompt = f"""{user_part_1}
                 Analysis of the high-level persuasion strategy known as 'Attack on Reputation':
                 {first_explanation}
                 Analysis of the high-level persuasion strategy known as 'Justification'
                 {second_explanation}
                 Analysis of the high-level persuasion strategy known as 'Simplification'
                 {third_explanation}
                 Analysis of the high-level persuasion strategy known as 'Distraction'
                 {fourth_explanation}
                 Analysis of the high-level persuasion strategy known as 'Call'
                 {fifth_explanation}
                 Analysis of the high-level persuasion strategy known as 'Manipulative wording'
                 {sixth_explanation}
                 {user_part_2} Text:{text}. Answer:"""
        client = client_instance(model=model)
        completion = create_openai_chat_completion(
            client,
            model,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            context=f"pcot_one_task row={index}",
        )
        out_text = openai_completion_text(completion)
        dataframe.iloc[index, dataframe.columns.get_loc("system_prompt")] = system_prompt
        dataframe.iloc[index, dataframe.columns.get_loc("user_prompt")] = user_prompt
        dataframe.iloc[index, dataframe.columns.get_loc(column)] = out_text
        return index, out_text
    except Exception as e:
        print(f"Error processing row {index}: {e}")
        time.sleep(3)
        return None


def parallel_pcot(dataframe, method_type, col_with_content, column, filename, model,
                  system_prompt, user_part_1, user_part_2, generated_persuasion_analysis=None):
    """
    Parallelized version of pcot_one_multistep.
    """
    # Ensure the columns exist
    dataframe["system_prompt"] = None
    dataframe["user_prompt"] = None
    dataframe[column] = None

    # Ensure the directory for the file exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    max_workers = _thread_pool_max_workers_for_model(model)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        if method_type == "pcot_one_detailed_multistep":
            for it, (text, persuasion) in tqdm(
                    enumerate(zip(dataframe[col_with_content], dataframe[generated_persuasion_analysis]))):
                futures.append(
                    executor.submit(process_pcot_multistep_or_ensemble, it, text, persuasion, model, dataframe, column,
                                    system_prompt, user_part_1, user_part_2)
                )

    # Wait for all threads to complete
    concurrent.futures.wait(futures)

    # Save the results to a CSV
    dataframe.to_csv(filename, index=False)

    return dataframe


def process_text(df, model, output_file_path, system_prompt, user_prompt):
    """Processes text with parallel OpenAI-compatible backends."""
    try:
        logging.info("Starting text processing.")
        parallel_text_processing(
            dataframe=df.copy(),
            col_with_content="content",
            column="generated_pred",
            filename=output_file_path,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        logging.info(f"Processing completed successfully. Results saved to: {output_file_path}")
    except Exception as e:
        logging.error("An error occurred during text processing.", exc_info=True)
