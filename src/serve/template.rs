//! Chat prompt formats. `Fmt::Auto` picks one from the markers in the GGUF's own chat template
//! (no template, as in old merges like MythoMax, means Alpaca, which those are tuned on).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fmt {
    Auto,
    Alpaca,
    ChatMl,
    Llama2,
    Llama3,
    Mistral,
    /// Mistral Small 3.x / Magistral "V7-Tekken": [SYSTEM_PROMPT]…[/SYSTEM_PROMPT][INST]…[/INST]
    MistralV7,
    Vicuna,
    Gemma,
    /// Qwen3.5 / Qwen3.8: ChatML with native `<think>\n` reasoning turn.
    Qwen35,
    /// Qwen3.5 / Qwen3.8 with thinking disabled (`<think>\n\n</think>\n\n`).
    Qwen35NoThink,
    /// Qwen4: ChatML with a fixed "Reasoning effort" system turn first and `<think>…</think>` at
    /// the start of every reply (thinking off: empty)
    Qwen4,
    /// Muse-Glimmer ATEM format (direct user reply channel)
    MuseGlimmer,
    /// Muse-Glimmer ATEM format with reasoning channel (`to=self`)
    MuseGlimmerThink,
}

pub const FMTS: [(Fmt, &str); 14] = [
    (Fmt::Auto, "auto"),
    (Fmt::Alpaca, "alpaca"),
    (Fmt::ChatMl, "chatml"),
    (Fmt::Llama2, "llama2"),
    (Fmt::Llama3, "llama3"),
    (Fmt::Mistral, "mistral"),
    (Fmt::MistralV7, "mistral-v7"),
    (Fmt::Vicuna, "vicuna"),
    (Fmt::Gemma, "gemma"),
    (Fmt::Qwen35, "qwen35"),
    (Fmt::Qwen35NoThink, "qwen35-nothink"),
    (Fmt::Qwen4, "qwen4"),
    (Fmt::MuseGlimmer, "muse-glimmer"),
    (Fmt::MuseGlimmerThink, "muse-glimmer-think"),
];

/// The text around each part of a prompt in one format, and the strings that end a reply.
#[derive(Clone, Debug, PartialEq)]
pub struct Tpl {
    /// always at the very start (Qwen4's reasoning-effort turn)
    pub head: &'static str,
    pub sys_pre: &'static str,
    pub sys_suf: &'static str,
    pub user_pre: &'static str,
    pub user_suf: &'static str,
    pub bot_pre: &'static str,
    pub bot_suf: &'static str,
    pub stops: Vec<String>,
}

impl Fmt {
    pub fn key(self) -> &'static str {
        FMTS.iter().find(|f| f.0 == self).map_or("auto", |f| f.1)
    }

    pub fn parse(s: &str) -> Option<Fmt> {
        FMTS.iter().find(|f| f.1.eq_ignore_ascii_case(s)).map(|f| f.0)
    }

    /// Auto: the GGUF chat template's markers decide.
    pub fn resolve(self, template: Option<&str>) -> Fmt {
        if self != Fmt::Auto {
            return self;
        }
        let Some(t) = template else { return Fmt::Alpaca };
        if t.contains("<|start|>system<|message|>") || t.contains("Muse Glimmer") {
            Fmt::MuseGlimmer
        } else if t.contains("Reasoning effort is set to xhigh") && t.contains("<think>") {
            Fmt::Qwen35
        } else if t.contains("Reasoning effort is set to") && t.contains("<think>") {
            Fmt::Qwen4
        } else if t.contains("<|im_start|>") && t.contains("<think>") {
            Fmt::Qwen35
        } else if t.contains("<|im_start|>") {
            Fmt::ChatMl
        } else if t.contains("<|start_header_id|>") {
            Fmt::Llama3
        } else if t.contains("<start_of_turn>") {
            Fmt::Gemma
        } else if t.contains("<<SYS>>") {
            Fmt::Llama2
        } else if t.contains("[SYSTEM_PROMPT]") {
            Fmt::MistralV7
        } else if t.contains("[INST]") {
            Fmt::Mistral
        } else if t.contains("USER:") || t.contains("ASSISTANT:") {
            Fmt::Vicuna
        } else if t.contains("### Instruction") {
            Fmt::Alpaca
        } else {
            Fmt::ChatMl
        }
    }

    pub fn tpl(self) -> Tpl {
        let t = |sys_pre, sys_suf, user_pre, user_suf, bot_pre, bot_suf, stops: &[&str]| Tpl {
            head: "", sys_pre, sys_suf, user_pre, user_suf, bot_pre, bot_suf, stops: stops.iter().map(|s| s.to_string()).collect(),
        };
        match self {
            Fmt::Auto | Fmt::Alpaca => t("", "\n\n", "### Instruction:\n", "\n\n", "### Response:\n", "\n\n", &["### Instruction", "### Input", "### Response"]),
            Fmt::ChatMl => t("<|im_start|>system\n", "<|im_end|>\n", "<|im_start|>user\n", "<|im_end|>\n", "<|im_start|>assistant\n", "<|im_end|>\n", &["<|im_end|>", "<|im_start|>"]),
            Fmt::Llama2 => t("[INST] <<SYS>>\n", "\n<</SYS>>\n\n", "[INST] ", " [/INST]\n", "", "\n", &["[INST]", "</s>"]),
            Fmt::Llama3 => t(
                "<|start_header_id|>system<|end_header_id|>\n\n", "<|eot_id|>",
                "<|start_header_id|>user<|end_header_id|>\n\n", "<|eot_id|>",
                "<|start_header_id|>assistant<|end_header_id|>\n\n", "<|eot_id|>",
                &["<|eot_id|>", "<|start_header_id|>"],
            ),
            Fmt::Mistral => t("[INST] ", " [/INST]\n", "[INST] ", " [/INST]\n", "", "\n", &["[INST]", "</s>"]),
            // no spaces or newlines around the markers (as in the model's own template)
            Fmt::MistralV7 => t("[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]", "", "</s>", &["[INST]", "</s>", "[/INST]"]),
            Fmt::Vicuna => t("", "\n\n", "USER: ", "\n", "ASSISTANT: ", "\n", &["USER:", "ASSISTANT:"]),
            Fmt::Qwen35 => t(
                "<|im_start|>system\n",
                "<|im_end|>\n",
                "<|im_start|>user\n",
                "<|im_end|>\n",
                "<|im_start|>assistant\n<think>\n",
                "<|im_end|>\n",
                &["<|im_end|>", "<|im_start|>"],
            ),
            Fmt::Qwen35NoThink => t(
                "<|im_start|>system\n",
                "<|im_end|>\n",
                "<|im_start|>user\n",
                "<|im_end|>\n",
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                "<|im_end|>\n",
                &["<|im_end|>", "<|im_start|>"],
            ),
            Fmt::Qwen4 => Tpl {
                head: "<|im_start|>system
Reasoning effort is set to off.<|im_end|>
",
                ..t("<|im_start|>system
", "<|im_end|>
", "<|im_start|>user
", "<|im_end|>
", "<|im_start|>assistant
<think></think>", "<|im_end|>
", &["<|im_end|>", "<|im_start|>"])
            },
            Fmt::Gemma => t("<start_of_turn>user\n", "<end_of_turn>\n", "<start_of_turn>user\n", "<end_of_turn>\n", "<start_of_turn>model\n", "<end_of_turn>\n", &["<end_of_turn>", "<start_of_turn>"]),
            Fmt::MuseGlimmer => t(
                "<|start|>system<|message|>",
                "\n\nReasoning strength: 8.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>",
                "<|start|>user<|message|>",
                "<|eot|>",
                "<|start|>assistant to=user<|message|>",
                "<|eot|>",
                &["<|eot|>", "<|end_of_text|>"],
            ),
            Fmt::MuseGlimmerThink => t(
                "<|start|>system<|message|>",
                "\n\nReasoning strength: 256.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>",
                "<|start|>user<|message|>",
                "<|eot|>",
                "<|start|>assistant to=self<|message|>",
                "<|eot|>",
                &["<|eot|>", "<|end_of_text|>"],
            ),
        }
    }
}

/// One turn of a conversation.
#[derive(Clone, Debug)]
pub struct Turn {
    pub user: bool,
    pub text: String,
}

impl Tpl {
    /// The whole prompt: system, the turns, and the start of the next reply. The engine reuses the
    /// cached prefix, so building it again each turn only prefills the new part.
    pub fn build(&self, system: &str, turns: &[Turn]) -> String {
        let mut s = String::from(self.head);
        if !system.trim().is_empty() {
            s.push_str(self.sys_pre);
            s.push_str(system.trim());
            s.push_str(self.sys_suf);
        }
        for t in turns {
            let (pre, suf) = if t.user { (self.user_pre, self.user_suf) } else { (self.bot_pre, self.bot_suf) };
            s.push_str(pre);
            s.push_str(t.text.trim());
            s.push_str(suf);
        }
        s.push_str(self.bot_pre);
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_format() {
        assert_eq!(Fmt::Auto.resolve(None), Fmt::Alpaca);
        assert_eq!(Fmt::Auto.resolve(Some("{% for m in messages %}<|im_start|>{{m.role}}")), Fmt::ChatMl);
        assert_eq!(Fmt::Auto.resolve(Some("[INST] <<SYS>>")), Fmt::Llama2);
        assert_eq!(Fmt::Auto.resolve(Some("[INST] {{ m }} [/INST]")), Fmt::Mistral);
        assert_eq!(Fmt::Auto.resolve(Some("{{ bos_token }}[SYSTEM_PROMPT]{{ s }}[/SYSTEM_PROMPT][INST]{{ m }}[/INST]")), Fmt::MistralV7);
        assert_eq!(Fmt::Mistral.resolve(Some("<|im_start|>")), Fmt::Mistral);
    }

    #[test]
    fn build_chatml() {
        let t = Fmt::ChatMl.tpl();
        let p = t.build("Be nice.", &[Turn { user: true, text: "Hi".into() }, Turn { user: false, text: "Hello!".into() }, Turn { user: true, text: "How are you?".into() }]);
        assert_eq!(
            p,
            "<|im_start|>system\nBe nice.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n\
             <|im_start|>user\nHow are you?<|im_end|>\n<|im_start|>assistant\n"
        );
    }
}
