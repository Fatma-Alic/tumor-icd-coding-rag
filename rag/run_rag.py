import pandas as pd
import os
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch
from eval_config import FOUR_BIT

from rag.generate_responses_system_prompt import generate_and_save_responses_base_model, load_eval_dataset, generate_and_save_responses_peft_model, save_total_time
from analyze_multiple_responses_with_F1_CI import analyze_multiple_responses_on_model
from transformers import AutoTokenizer
from pathlib import Path
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import torch

def cuda_soft_cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_enable_fp32_cpu_offload=False
)

def load_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def rag_evaluation_base_model(eval_data_path):
    """
    Zur Evaluierung der generierten Fragen aus dem (Embedding + Classifier)-Model mit dem untrainierten Model Llama-3.1-8B-Instruct

    Args:
        None

    Returns:
        None
    """
    # Tokenisierung und Datenvorbereitung
    tokenizer = load_tokenizer("meta-llama/Llama-3.3-70B-Instruct")
    #tokenizer = load_tokenizer("meta-llama/Llama-3.1-8B-Instruct")

    eval_data = {'tokenizer': tokenizer, 'data': load_eval_dataset(eval_data_path, tokenizer, dataset_usage_percentage = 100)}

    generation_config = {
        "max_new_tokens": 20,
        "do_sample": False,
        "pad_token_id": tokenizer.eos_token_id,
        "temperature": None,
        "top_p": None,
        "top_k": None,
    }

    """
    max_length: legt die maximale Länge des generierten Textes fest,
    temperature:  steuert die Zufälligkeit der Textgenerierung (ein hoher Wert bedeutet der Generator trifft mehr zufällige Entscheidungen),
    top_p/nucleus sampling: steuert die Auswahl von Token für die zur Textgenerierung
    """

    file_stem = Path(eval_data_path).stem
    output_dir = f"./prompt_formats/answers_check/{file_stem}"
    #output_dir = f"./Zero-shot-prompting/Llama-3.1-8B/LLM_base/Filtered/{file_stem}"
    os.makedirs(output_dir, exist_ok=True)

    result = generate_and_save_responses_base_model(
       #model_key = 'Llama-3.1-8B',
       model_key = 'Llama-3.3-70B',
       #base_model_name = "meta-llama/Llama-3.1-8B-Instruct",
       base_model_name = "meta-llama/Llama-3.3-70B-Instruct",
       eval_data = eval_data,
       generation_config = generation_config,
       output_dir = output_dir,
       result_file_name = "responses_epoch_0.json",
       eval_data_name = file_stem,
       batch_size = 64,
       rewrite_prompts = True,
       quantization_config=FOUR_BIT
    )

    save_total_time(output_dir, model_key='Llama-3.3-70B', dataset_name=file_stem, total_seconds=result)
    print(f'Generierung ist abgeschlossen für {eval_data_path}')


def load_peft_model(base_model_name: str, model_dir: str):
    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            device_map="auto", #verteilt das Modell automatisch auf die GPU(s) (1)
            #device_map="balanced_low_0",
            torch_dtype=torch.float16,
            trust_remote_code=True,
            quantization_config=None

        )
        model = PeftModel.from_pretrained(base_model, model_dir) #verwendet nur die Gewichte, um Platz zu sparen
        model.eval()
        print(base_model.hf_device_map)
        return base_model
    except Exception as e:
        print(f"Fehler beim Laden des PEFT-Modells: {e}")
        return None

def rag_evaluation_peft_model(eval_data_path):
    """
    Zur Evaluierung der generierten Fragen aus dem (Embedding + Classifier)-Model mit dem trainierten Model Llama-3.1-8B-Instruct

    Args:
        None

    Returns:
        None
    """


    tokenizer = load_tokenizer("meta-llama/Llama-3.3-70B-Instruct")
    #tokenizer = load_tokenizer("meta-llama/Llama-3.1-8B-Instruct")
    eval_data = {'tokenizer': tokenizer, 'data': load_eval_dataset(eval_data_path, tokenizer, dataset_usage_percentage = 100)}
    print("[tok] in generate_epoch_responses in meiner main:", id(tokenizer), tokenizer.padding_side)

    generation_config = {
        "max_new_tokens": 20,
        "do_sample": False,
        "pad_token_id": tokenizer.eos_token_id,
        "temperature": None,
        "top_p": None,
        "top_k": None,
    }

    file_stem = Path(eval_data_path).stem
    #output_dir = f"./Word2Vec_output/Llama-3.3-70B/LLM_peft/{file_stem}"
    output_dir = f"./ICDO/Classifier/Tumordiagnose/Extended_Label/Llama-3.3-70B/LLM_peft/Filtered/{file_stem}"
    os.makedirs(output_dir, exist_ok=True)

    result = generate_and_save_responses_peft_model(
        #model_key = 'Llama-3.1-8B',
        model_key ='Llama-3.3-70B',
        base_model_name ="meta-llama/Llama-3.3-70B-Instruct",
        #base_model_name ="meta-llama/Llama-3.1-8B-Instruct",
        #model_dir = '/srv/llms/llit/250301_finetune_llama3.1-8B/checkpoint-172706/',
        model_dir ='/srv/llms/llit/final_finetune/Llama-3.3-70B/checkpoint-129529/',
        eval_data = eval_data,
        generation_config = generation_config,
        output_dir = output_dir,
        result_file_name = 'responses_epoch_0.json',
        eval_data_name = file_stem,
        batch_size= 64,
        quantization_config=FOUR_BIT
    )
    save_total_time(output_dir, model_key='Llama-3.3-70B', dataset_name=file_stem, total_seconds=result)
    print("[tok] in generate_epoch_responses in meiner main:", id(tokenizer), tokenizer.padding_side)


if __name__ == "__main__":
    cuda_soft_cleanup()
    QUESTIONS_DIR = "/home/alic/LLIT-RAG/prompt_formats"

    NUR_EINE_DATEI = True   # True: nur EVAL_FILE generieren + auswerten | False: alle *_System_Few_Shot_Prompt_*-Dateien
    EVAL_FILE = "/home/alic/LLIT-RAG/prompt_formats/Constrained_System_shot.json"
    QUESTIONS_DIR = "/home/alic/LLIT-RAG/prompt_formats"
    ANSWERS_DIR = "./prompt_formats/answers_check"   # muss zu output_dir in rag_evaluation_base_model passen
    MODEL_KEY = "Llama-3.3-70B"                      # muss zu model_key in rag_evaluation_base_model passen
    result_path = os.path.join(ANSWERS_DIR, "results")

    if NUR_EINE_DATEI:
        # 1) Antworten generieren:
        #    ./prompt_formats/answers_check/<Dateiname>/Llama-3.3-70B/<Dateiname>/responses_epoch_0.json
        rag_evaluation_base_model(EVAL_FILE)

        # 2) Antworten auswerten (erwartet den Modell-Ordner, in dem der Ordner <Dateiname> liegt):
        #    ./prompt_formats/answers_check/results/Llama-3.3-70B/<Dateiname>/...
        llm_path = os.path.join(ANSWERS_DIR, Path(EVAL_FILE).stem, MODEL_KEY)
        analyze_multiple_responses_on_model(llm_path, result_path)
        print(f"Auswertung gespeichert in: {os.path.join(result_path, MODEL_KEY, Path(EVAL_FILE).stem)}")

    """
    #Zum Generieren von Antworten
    for root, dirs, files in os.walk(QUESTIONS_DIR):
        for file in files:
            if file.endswith(".json") and "_System_Few_Shot_Prompt_" in file:
                path = os.path.join(root, file)
                print(f"→ Evaluating: {path}")
                try:
                    print(path)
                    rag_evaluation_base_model(path)
                    #rag_evaluation_peft_model(path)
                except Exception as e:
                    print(f"Fehler bei {file}: {e}")



    # Zur Evaluierung der Antworten
    result_path = os.path.join(BASE_DIR, "results")

    for modelname in os.listdir(BASE_DIR):
        if modelname == "results":
            continue

        model_path = os.path.join(BASE_DIR, modelname)
        llm_path = os.path.join(model_path, "Llama-3.3-70B")

        if os.path.isdir(llm_path):
            print(f"LLM-Ordner gefunden: {llm_path}")
            try:
                analyze_multiple_responses_on_model(llm_path, result_path)
                print('gespeichert')
            except Exception as e:
                print(f" Fehler bei {llm_path}: {e}")
    """

