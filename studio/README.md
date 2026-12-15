# CodeGenAI Studio

Generate Python in your browser and compare the trained adapter with the original Qwen model.

## Run on Windows

1. Extract the **entire ZIP** to a writable local folder. Keep the adapter folder beside studio.py.
2. On a new PC install [64-bit Python 3.11](https://www.python.org/downloads/release/python-3119/) with the Python launcher. If needed, check that `py -3.11 --version` works in PowerShell.
3. Double-click **Start CodeGenAI.cmd**. First launch installs CPU PyTorch and the other Python packages, then downloads about 3.1 GB of Qwen weights. Allow space for both the model and the packages. Keep the terminal open.
4. Studio opens when ready. If the browser stays closed, use the address printed in the terminal, usually http://127.0.0.1:7865. To shut down, press Ctrl+C in the terminal.

If an Ubuntu WSL environment already has the training project at ~/projects/CodeGenAI with its .venv, Studio uses that Python installation and its PyTorch configuration. The launcher can use another port if an older app is open. On a fresh Windows installation, generation runs on CPU and may take longer.

Once setup and the model download finish, future launches use local files. To transfer the model for offline use, copy a complete base_model folder beside studio.py. Python packages must also be installed on the destination PC.

## Quick demo

1. Choose **Linked list**. The **Example** badge marks a saved example. Select **Generate code** or press Ctrl+Enter to produce a fresh answer locally.
2. For a comparison, enable **Compare models**, keep 512 tokens, then click **Generate both**. Studio runs the same prompt first with the adapter, then without it. Select **CodeGenAI** or **Base Qwen** to inspect each result.
3. Check what happens for an empty list and for the values 4, 2, 4, 7, 4. The expected counts are 0 and 3. **Syntax valid** means the code compiles. Studio never executes generated code. Review logic and edge cases separately.
4. Try a different request, including the signature, constraints, and example inputs and outputs. For instance, try the following.

> Write a Python function first_cool_hour(temps, limit) returning the index of the first reading strictly below limit. Skip None and return -1 if none qualify. For example first_cool_hour([None, 21, 20, 18], 20) == 3 and first_cool_hour([], 12) == -1.

Edit the output directly. If Python reports a syntax error, select **Prepare fix** to add the code and error to your prompt. Check it and generate again. **Insert code** appends it to the prompt so you can ask for revisions. Use **Ctrl+S** to download the active Python file or **Esc** to stop generation. If a result is cut short, increase Max tokens. **History** stores the last 20 generations, including prompts, in this browser. Clear it before sharing a computer. Edits are not stored in history.

Open **Model details** for the paired validation results. The Studio demo covers generation, comparison and syntax checking. Running the separate project's benchmark and automated test-based correction requires its Docker sandbox.

## Model and attribution

- Base model: [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct), [Apache 2.0](adapter/LICENSE-Qwen.txt). Revision 2e1fd397ee46e1388853d2af2c993145b0f1098a.
- Included adapter: [CodeGenAI](https://github.com/eliasokhn/CodeGenAI), rank 16, query and value projections, checkpoint 1700. The 5,000-example experiment retained 4,959 training and 299 validation examples after length filtering.
- Training data: Xu et al., [KodCode-V1](https://huggingface.co/datasets/KodCode/KodCode-V1), via [F-A-I-L/kodcode-verified-python-235k](https://huggingface.co/datasets/F-A-I-L/kodcode-verified-python-235k). The project filtered and formatted a subset for Python instruction tuning. For noncommercial use. Dataset license [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
