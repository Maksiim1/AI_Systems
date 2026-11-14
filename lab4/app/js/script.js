const $ = (id) => document.getElementById(id);
let abortController = null;

const SYSTEM_PROMPTS = {
  cards: "Ти — академічний асистент. Твоє завдання: на основі наданого тексту створити навчальні картки формату 'Питання: ... / Відповідь: ...'. Відповідай ТІЛЬКИ українською мовою, чітко за змістом тексту, без вступних та завершальних фраз.",
  quiz: "Ти — викладач. Склади тестові питання з трьома варіантами відповіді (А, Б, В) за наданим текстом та вкажи правильну літеру після кожного питання. Відповідай ТІЛЬКИ українською мовою без зайвих коментарів.",
  summary: "Ти — технічний редактор. Стисло виклади головну суть наданого тексту у вигляді нумерованого списку тез українською мовою. Не додавай фактів, яких немає в тексті."
};

function showError(msg) {
  const box = $("errorBox");
  box.textContent = msg;
  box.style.display = "block";
}

function hideError() {
  $("errorBox").style.display = "none";
}

$("generateBtn").addEventListener("click", async () => {
  hideError();
  const text = $("sourceText").value.trim();
  if (!text) {
    showError("Помилка: введіть текст конспекту перед запуском генерації.");
    return;
  }
  if (text.length > 4000) {
    showError("Помилка: текст занадто довгий (понад 4000 символів). Скоротіть фрагмент, щоб не перевищити контекстне вікно.");
    return;
  }

  const baseUrl = $("baseUrl").value.trim().replace(/\/+$/, "");
  const model = $("model").value.trim();
  const mode = $("mode").value;
  const count = $("count").value;

  $("generateBtn").disabled = true;
  $("stopBtn").disabled = false;
  $("resultCard").style.display = "block";
  $("output").textContent = "Очікування відповіді від моделі...";
  $("stats").textContent = "";
  $("status").textContent = "Генерація триває...";

  abortController = new AbortController();
  const timeoutId = setTimeout(() => abortController.abort("timeout"), 90000);

  const startTime = performance.now();
  let firstTokenTime = null;
  let fullText = "";
  let completionTokens = null;

  try {
    const response = await fetch(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "Authorization": "Bearer local" },
      signal: abortController.signal,
      body: JSON.stringify({
        model,
        stream: true,
        stream_options: { include_usage: true },
        temperature: 0.2,
        max_tokens: 700,
        reasoning_effort: "none",
        messages: [
          { role: "system", content: SYSTEM_PROMPTS[mode] },
          { role: "user", content: `Кількість пунктів: ${count}.\n\nТекст:\n${text}` }
        ]
      })
    });

    if (!response.ok) {
      const errText = await response.text();
      throw new Error(`Сервер повернув помилку HTTP ${response.status}: ${errText.slice(0, 180)}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();

      for (const line of lines) {
        if (!line.startsWith("data: ") || line === "data: [DONE]") continue;
        const chunk = JSON.parse(line.slice(6));
        if (chunk.usage?.completion_tokens) {
          completionTokens = chunk.usage.completion_tokens;
        }
        const piece = chunk.choices?.[0]?.delta?.content;
        if (piece) {
          if (firstTokenTime === null) {
            firstTokenTime = performance.now();
            $("output").textContent = "";
          }
          fullText += piece;
          $("output").textContent = fullText;
        }
      }
    }

    if (!fullText.trim()) {
      throw new Error("Модель повернула порожню відповідь. Перевірте назву моделі або вимкніть режим міркування.");
    }

    const endTime = performance.now();
    const ttft = ((firstTokenTime - startTime) / 1000).toFixed(2);
    const total = ((endTime - startTime) / 1000).toFixed(2);
    const speed = completionTokens && endTime > firstTokenTime
      ? ((completionTokens - 1) / ((endTime - firstTokenTime) / 1000)).toFixed(1)
      : null;

    $("stats").textContent = `TTFT: ${ttft} с · Загальний час: ${total} с`
      + (completionTokens ? ` · Токенів: ${completionTokens}` : "")
      + (speed ? ` · Швидкість: ${speed} tokens/s` : "");
    $("status").textContent = "Готово";
  } catch (err) {
    if (abortController.signal.reason === "timeout") {
      showError("Помилка таймауту (90 с): сервер занадто довго не відповідає.");
    } else if (err.name === "AbortError") {
      $("status").textContent = "Зупинено користувачем";
    } else if (err.message.includes("Failed to fetch")) {
      showError("Не вдалося підключитися до сервера. Переконайтеся, що Ollama запущена на http://localhost:11434.");
    } else {
      showError(`Помилка: ${err.message}`);
    }
    if (!fullText) $("resultCard").style.display = "none";
    $("status").textContent = "Помилка";
  } finally {
    clearTimeout(timeoutId);
    $("generateBtn").disabled = false;
    $("stopBtn").disabled = true;
  }
});

$("stopBtn").addEventListener("click", () => abortController?.abort());
$("clearBtn").addEventListener("click", () => {
  $("sourceText").value = "";
  $("resultCard").style.display = "none";
  hideError();
  $("status").textContent = "Очищено";
});