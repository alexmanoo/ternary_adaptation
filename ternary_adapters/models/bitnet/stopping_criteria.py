
from transformers import StoppingCriteria, StoppingCriteriaList
import torch

class StoppingCriteriaSub(StoppingCriteria):
    def __init__(self, stop_token, tokenizer):
        super().__init__()
        stop_token_ids = tokenizer(stop_token, return_tensors='pt', add_special_tokens=False)['input_ids']
        stop_token_ids = stop_token_ids[0].tolist()

        if len(stop_token_ids) > 1:
            stop_token_ids = stop_token_ids[1:]

        self.stop_token_ids = stop_token_ids
        self.tokenizer = tokenizer
        self.last_n_tokens = []

    # def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
    #     last_token = input_ids[0][-1].item()
    #     # print(f"Stops {self.stop_token_ids}")

    #     # add last token to last_n_tokens, and limit to len(stop_token_ids) - 1
    #     if len(self.last_n_tokens) >= len(self.stop_token_ids):
    #         self.last_n_tokens.pop(0)
    #     self.last_n_tokens.append(last_token)
        
    #     # print(f"Last tokens: {self.last_n_tokens}")

    #     # check if they are equal
    #     if self.last_n_tokens == self.stop_token_ids:
    #         return True

    #     return False

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        last_token = input_ids[0][-1].item()
        self.last_n_tokens = (self.last_n_tokens + [last_token])[-len(self.stop_token_ids):]
        # Print decoded tokens as well
        # decoded = self.tokenizer.decode(input_ids[0].tolist(), clean_up_tokenization_spaces=False)
        # print(f"Full decoded output: {decoded}")
        # print(f"Generated token: {last_token}, Last sequence: {self.last_n_tokens}, Expected: {self.stop_token_ids}")
        if self.last_n_tokens == self.stop_token_ids:
            return True
        return False

class StoppingTokenCriteria(StoppingCriteriaList):
    def __init__(self, stop_token, tokenizer):
        self.stop_token = stop_token
        self.tokenizer = tokenizer
        stopping_criteria = StoppingCriteriaSub(tokenizer=self.tokenizer, stop_token=stop_token)
        super().__init__([stopping_criteria])