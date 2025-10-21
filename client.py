import requests
import json
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from modelscope.msdatasets import MsDataset

ds =  MsDataset.load('liucong/Chinese-DeepSeek-R1-Distill-data-110k-SFT', subset_name='default', split='train')

# print(ds['instruction'][0:10])


# 定义请求的 URL 和头部信息
url = "http://localhost:8100/v1/completions"
headers = {
    "Content-Type": "application/json"
}

# 定义不同的提示列表
prompt_list = [
    "现在我遇上了一些麻烦，你是一个AI助手，帮助我解决以下问题。",
    "现在我遇上了一些麻烦，请给我一些关于以下问题的建议",
    "现在我遇上了一些麻烦，我需要你的帮助来完成这个任务。",
    "现在我遇上了一些麻烦，请告诉我你对这个问题的看法。",
    "现在我遇上了一些麻烦，你能帮我分析一下这个问题吗？",
    "现在我遇上了一些麻烦，请给我一些关于这个主题的见解。",
    "现在我遇上了一些麻烦，我想知道你对这个问题的看法。",
    "现在我遇上了一些麻烦，请帮我解决这个问题。",
    "现在我遇上了一些麻烦，你能给我一些建议吗？"
]

# 定义发送请求的函数
def send_request(user_id, request_id):
    prompt = ds['instruction'][request_id]
    if random.choice([True, False]):
        selected = random.choice(prompt_list)
        prompt = f"{selected}{prompt}"
    # prompt = random.choice(prompt_list)
    # 定义请求的负载
    data = {
        "model": "Llama",
        "prompt": prompt,
        "max_tokens": 100,
        "temperature": 0
    }
    
    # 发送 POST 请求
    response = requests.post(url, headers=headers, data=json.dumps(data))
    
    # 返回用户ID、请求ID和响应
    return user_id, request_id, response

# 模拟10个用户，每个用户循环发送50次请求
num_users = 10
num_requests_per_user = 50

# 使用 ThreadPoolExecutor 来并行发送请求
with ThreadPoolExecutor(max_workers=20) as executor:
    futures = []
    id = 0

    for user_id in range(num_users):
        for request_id in range(num_requests_per_user):
            # 提交请求到线程池
            futures.append(executor.submit(send_request, user_id + 1, id))
            id += 1

    # 处理完成的请求
    for future in as_completed(futures):
        try:
            user_id, request_id, response = future.result()
            
            # 打印响应内容
            # if response.status_code == 200:
            #     file_path = f"./outputs/{request_id}.txt"
            #     with open(file_path, 'w', encoding='utf-8') as f:
            #         json.dump(response.json(), f, ensure_ascii=False, indent=4)
            if response.status_code == 200:
                print(f"User {user_id}, Request {request_id} received response: {response.json()}")
            else:
                print(f"User {user_id}, Request {request_id} failed with status code: {response.status_code}")

        except Exception as e:
            print(f"An error occurred: {e}")

# total_id = 0
# for user_id in range(num_users):
#     for request_id in range(num_requests_per_user):
#         try:
#             user, req, response = send_request(user_id, total_id)
#             if response.status_code == 200:
#                 print(f"User {user_id}, Request {total_id} received response: {response.json()}")
#         except Exception as e:
#             print(f"An error occurred: {e}")
#         total_id += 1