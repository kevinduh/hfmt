"""The dataset class that verl loads our parquet files with (verl's ``data.custom_cls``; feature 19_verl_setup).

Needs verl, so nothing else imports it. It turns a row of hfmt/rl_data.py into what verl expects: the prompt from
``data.instruction`` with the function SFT uses, and the source and reference for the reward. verl then drops prompts
longer than ``data.max_prompt_length`` and renders the rest with ``data.apply_chat_template_kwargs``.
"""

from verl.utils.dataset.rl_dataset import RLHFDataset

from hfmt.mt_model import format_input_prompt

DATA_SOURCE = "mt"      # part of verl's validation metric names; the same for every row, so that they are averaged


def to_verl_row(row, index, instruction):
    """One parquet row in verl's format."""
    return {"data_source": DATA_SOURCE,
            "prompt": format_input_prompt(instruction, row["source"]),
            "reward_model": {"style": "rule", "ground_truth": row["reference"]},
            "extra_info": {"index": index, "source": row["source"]}}


class RLTranslationDataset(RLHFDataset):
    """Reads two extra keys of verl's data config: ``instruction``, and ``require_reference`` (true: use only the rows
    that have a reference)."""

    def maybe_filter_out_long_prompts(self, dataframe=None):
        """verl calls this right after loading the files, before it needs any prompt."""
        if self.config.require_reference:
            dataframe = dataframe.filter(lambda reference: reference is not None, input_columns="reference")
            print(f"rows with a reference: {len(dataframe)}")
        dataframe = dataframe.map(to_verl_row, with_indices=True, remove_columns=dataframe.column_names,
                                  fn_kwargs={"instruction": self.config.instruction}, desc="Building prompts")
        kept = super().maybe_filter_out_long_prompts(dataframe)
        print(f"{', '.join(self.data_files)}: {len(dataframe) - len(kept)} of {len(dataframe)} prompts are longer than "
              f"{self.max_prompt_length} tokens and are left out")
        return kept
