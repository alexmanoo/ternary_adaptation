# Inspired from https://github.com/Oxen-AI/BitNet-1.58-Instruct
import time

# Base class for all models
class Model:
    def __init__(self):
        self._build()

    def _build(self):
        raise NotImplementedError("Model must implement _build()")

    def _predict(self, data):
        raise NotImplementedError("Model must implement _predict()")

    def _replace_with_custom_layer(self, old_layer, new_layer):
        raise NotImplementedError("Model must implement __replace_layer()")

    # Wrapper around _predict() that adds timing etc.
    def predict(self, data, with_timing=False):
        if with_timing:
            start_time = time.time()

        output = self._predict(data)
        
        if with_timing:
            end_time = time.time()
            duration = end_time - start_time
            print(f"Time: {duration}s")

        return output

    def _set_all_gradients(self, requires_grad):
        n = 0
        for param in self.model.parameters():
            n += 1
            param.requires_grad = requires_grad

        print(f"Set {n} parameters to requires_grad={requires_grad}")
                

    def _get_num_parameters(self, only_trainable=False):
        if only_trainable:
            return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        else:
            return sum(p.numel() for p in self.model.parameters())
        

    def _print_parameters_stats(self):
        total_params = self._get_num_parameters()
        trainable_params = self._get_num_parameters(only_trainable=True)
        percent_trainable = trainable_params / total_params * 100

        print(f"Total parameters after replacing layers: {total_params}")
        print(f"Trainable parameters after replacing layers: {trainable_params}")
        print(f"Percent trainable parameters: {percent_trainable}%")


    def _verify_trainable_params(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                # assert that name ends in ".A"
                assert name.endswith(".A") or name.endswith(".B"), f"Trainable parameter {name} does not end with .A or .B"