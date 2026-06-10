package dialog

import (
	"context"
	"embed"
	"encoding/json"
	"fmt"
	"html"
	"html/template"
	"path"
	"slices"
	"strings"
	"time"

	"human-detection-v2/internal/models"

	"github.com/rs/zerolog/log"
	"github.com/sashabaranov/go-openai"
)

var (
	fronterTmplFilename   = "data/fronter/system_prompt.tmpl.txt"
	fronterSchemaFilename = "data/fronter/response_schema.json"
)

var fronterSystemPromptTemplate *template.Template
var fronterResponseSchema Schema

func init() {
	var err error

	fronterSystemPromptTemplate, err = loadFrtonerSystemPromptTemplate()
	if err != nil {
		log.Fatal().Err(err).Msg("unable to load system prompt template")
	}

	fronterResponseSchema, err = loadFronterJSONSchema()
	if err != nil {
		log.Fatal().Err(err).Msg("unable to load response schema")
	}
}

//go:embed data
var dataFS embed.FS

func loadFrtonerSystemPromptTemplate() (*template.Template, error) {
	tmpl, err := template.New(path.Base(fronterTmplFilename)).ParseFS(dataFS, fronterTmplFilename)
	if err != nil {
		return nil, fmt.Errorf("unable to parse template files: %w", err)
	}
	return tmpl, nil
}

func loadFronterJSONSchema() (Schema, error) {
	schemaBytes, err := dataFS.ReadFile(fronterSchemaFilename)
	if err != nil {
		return nil, fmt.Errorf("error reading schema file: %w", err)
	}

	var js json.RawMessage
	if err := json.Unmarshal(schemaBytes, &js); err != nil {
		return nil, fmt.Errorf("invalid JSON schema: %w", err)
	}

	return Schema(schemaBytes), nil
}

const DefaultFronterEvaluationPrompt = `Here are the definitions for each category:

Qualified = Prospect qualified based on the questions and answered agreeably to be transferred to a specialist.
Qualified Hesitant = Prospect answered questions as if they were qualified and agreed to be transferred to a specialist but did express some resistance, hesitation or friction during the call.
Not Interested = Prospect expressed not interested or lack of interest in the offerings from the bot
Not Qualified = Prospect did not qualify based on their responses to the qualifying questions
Not Qualified Response = Bot didn't understand the Prospect (the Bot repeated questions or responded in an illogical way)
Prank = Prospect went thru steps as prank
Prank Minor = Minor pranking the bot
DNC = prospect asked to be put on Do Not Call List
Irate = Prospect's sentiment was extremely hostile without profanity
Robot Friction = Prospect was probing the bot about being a robot or AI
Language Barrier = Prospect indicated they did not speak English
Overlap = Prospect speaking at the same time as the BOT causing friction
Profanity = Prospect used profanity and Bot didn't recognize sentiment
Operator = Prospect explicitly requested to speak with a human operator/representative/agent before completing the qualification process, resulting in call termination
Other = Other category not provided in the options

Does the prospect appear to have genuine interest in speaking with someone based on their responses to the bot?`

func GetFronterSystemPrompt(transcript string, questions any, evaluationPrompt, extraInstructions string) (string, error) {
	encQuestions, err := json.Marshal(questions)
	if err != nil {
		return "", fmt.Errorf("unable to marshal questions: %w", err)
	}

	data := map[string]string{
		"EvaluationPrompt":  evaluationPrompt,
		"ExtraInstructions": extraInstructions,
		"Questions":         string(encQuestions),
		"Transcript":        transcript,
	}

	if evaluationPrompt == "" {
		data["EvaluationPrompt"] = DefaultFronterEvaluationPrompt
	}

	var systemPromptBldr strings.Builder
	if err := fronterSystemPromptTemplate.Execute(&systemPromptBldr, data); err != nil {
		return "", fmt.Errorf("unable to execute system prompt template: %w", err)
	}

	return systemPromptBldr.String(), nil
}

type Schema json.RawMessage

func (s Schema) MarshalJSON() ([]byte, error) {
	return []byte(s), nil
}

func GetFronterGenerativeResult(ctx context.Context, client *openai.Client, model models.LLMModel, systemPrompt string, text string) (*models.GenerativeResponse, error) {
	unixStartMs := time.Now().UnixMilli()

	messages := []openai.ChatCompletionMessage{
		{Role: "system", Content: systemPrompt},
		{Role: "user", Content: text},
	}

	req := openai.ChatCompletionRequest{
		Model:       string(model),
		Temperature: 1,
		MaxTokens:   2048,
		TopP:        1,
		Messages:    messages,
		ResponseFormat: &openai.ChatCompletionResponseFormat{
			Type: "json_schema",
			JSONSchema: &openai.ChatCompletionResponseFormatJSONSchema{
				Name:   "response",
				Strict: false,
				Schema: fronterResponseSchema,
			},
		},
	}

	switch model {
	case models.LLMModelGPT5, models.LLMModelGPT5Mini, models.LLMModelGPT5Nano:
		req.MaxCompletionTokens = 2048
		req.MaxTokens = 0
	case models.LLMModelGPT5Fast:
		req.Model = string(models.LLMModelGPT5)
		req.ReasoningEffort = "minimal"
		req.MaxCompletionTokens = 2048
		req.MaxTokens = 0
		// req.Verbosity = "low"
	default:
		req.Model = string(models.LLMModelGPT4o)
	}

	res, err := client.CreateChatCompletion(ctx, req)
	if err != nil {
		return nil, fmt.Errorf("unable to create chat completion: %w", err)
	}

	if len(res.Choices) == 0 {
		return nil, fmt.Errorf("no choices in response")
	}

	log.Debug().Any("res", res).Msg("generative response")

	msgContent := res.Choices[0].Message.Content
	// c.logEvent.Debug().Str("msgContent", msgContent).Send()

	resp := models.GenerativeResponse{}
	if err := json.Unmarshal([]byte(msgContent), &resp); err != nil {
		return nil, fmt.Errorf("unable to unmarshal bot response: %w", err)
	}

	resp.Action = strings.ToLower(strings.TrimSpace(resp.Action))
	if slices.Contains([]string{"dnc", "do not call", "do-not-call", "do_not_call", "donotcall"}, resp.Action) {
		resp.Action = string(models.CallDispositionDNC)
	}
	if slices.Contains([]string{"honeypot", "honey pot", "honey-pot", "honey_pot"}, resp.Action) {
		resp.Action = string(models.CallDispositionHoneypot)
	}

	resp.Disposition = strings.ToLower(strings.TrimSpace(resp.Disposition))
	if slices.Contains([]string{"dnc", "do not call", "do-not-call", "do_not_call", "donotcall"}, resp.Disposition) {
		resp.Disposition = string(models.CallDispositionDNC)
	}
	if slices.Contains([]string{"honeypot", "honey pot", "honey-pot", "honey_pot"}, resp.Disposition) {
		resp.Disposition = string(models.CallDispositionHoneypot)
	}

	for i, t := range resp.Transcripts {
		t.Text = html.UnescapeString(t.Text)
		resp.Transcripts[i] = t
	}

	resp.Usage.PromptTokens = res.Usage.PromptTokens
	resp.Usage.CompletionTokens = res.Usage.CompletionTokens
	resp.Usage.TotalTokens = res.Usage.TotalTokens
	resp.Usage.DurationMs = time.Now().UnixMilli() - unixStartMs

	log.Debug().Str("model", string(model)).Int("totalTokens", res.Usage.TotalTokens).Msg("generative usage")

	return &resp, nil
}

func GetFronterGenerativeResultFromMessages(ctx context.Context, client *openai.Client, model models.LLMModel, messages []openai.ChatCompletionMessage) (*models.GenerativeResponse, error) {
	unixStartMs := time.Now().UnixMilli()

	// for _, m := range messages {
	// 	log.Debug().Str("role", m.Role).Str("content", m.Content).Msg("GetGenerativeResult() message")
	// }

	if model == "" {
		model = models.LLMModelGPT4o
	}

	res, err := client.CreateChatCompletion(ctx, openai.ChatCompletionRequest{
		Model:       string(model),
		Temperature: 0.7,
		MaxTokens:   2048,
		TopP:        1,
		Messages:    messages,
		ResponseFormat: &openai.ChatCompletionResponseFormat{
			Type: "json_schema",
			JSONSchema: &openai.ChatCompletionResponseFormatJSONSchema{
				Name:   "response",
				Strict: false,
				Schema: fronterResponseSchema,
			},
		},
	})
	if err != nil {
		return nil, fmt.Errorf("unable to create chat completion: %w", err)
	}

	if len(res.Choices) == 0 {
		return nil, fmt.Errorf("no choices in response")
	}

	log.Debug().Any("res", res).Msg("generative response")

	msgContent := res.Choices[0].Message.Content
	// c.logEvent.Debug().Str("msgContent", msgContent).Send()

	resp := models.GenerativeResponse{}
	if err := json.Unmarshal([]byte(msgContent), &resp); err != nil {
		return nil, fmt.Errorf("unable to unmarshal bot response: %w", err)
	}

	if slices.Contains([]string{"dnc", "do not call", "do-not-call", "do_not_call", "donotcall"}, strings.ToLower(strings.TrimSpace(resp.Action))) {
		resp.Action = string(models.CallDispositionDNC)
	}
	if slices.Contains([]string{"honeypot", "honey pot", "honey-pot", "honey_pot"}, strings.ToLower(strings.TrimSpace(resp.Action))) {
		resp.Action = string(models.CallDispositionHoneypot)
	}

	resp.Disposition = strings.ToLower(strings.TrimSpace(resp.Disposition))

	if slices.Contains([]string{"honeypot", "honey pot", "honey-pot", "honey_pot"}, resp.Disposition) {
		resp.Disposition = string(models.CallDispositionHoneypot)
	}

	for i, t := range resp.Transcripts {
		t.Text = html.UnescapeString(t.Text)
		resp.Transcripts[i] = t
	}

	resp.Usage.PromptTokens = res.Usage.PromptTokens
	resp.Usage.CompletionTokens = res.Usage.CompletionTokens
	resp.Usage.TotalTokens = res.Usage.TotalTokens
	resp.Usage.DurationMs = time.Now().UnixMilli() - unixStartMs

	log.Debug().Str("model", string(model)).Int("totalTokens", res.Usage.TotalTokens).Msg("generative usage")

	return &resp, nil
}
