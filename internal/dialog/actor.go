package dialog

import (
	"context"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode"

	"human-detection-v2/internal/audio"
	"human-detection-v2/internal/calllogger"
	"human-detection-v2/internal/database"
	"human-detection-v2/internal/messagequeue"
	"human-detection-v2/internal/models"

	dialogflow "cloud.google.com/go/dialogflow/apiv2"
	"github.com/google/uuid"
	"github.com/rs/zerolog"
	"github.com/rs/zerolog/log"
	"github.com/sashabaranov/go-openai"
)

type Actor interface {
	Start()
	Stop()
}

type DialogActor struct {
	ctx                  context.Context
	transcriber          Transcriber
	call                 *models.Call
	convo                *models.Conversation
	logger               calllogger.Logger
	logEvent             zerolog.Logger
	db                   database.Database
	endedMutex           sync.Mutex
	ended                bool
	eventQueue           *messagequeue.Queue
	inboundBuffer        *audio.Buffer
	sessionClient        *dialogflow.SessionsClient
	sessionID            string
	streamConnected      bool
	streamText           chan string
	generativeAudioDone  chan bool
	lastTranscriptTime   time.Time
	lastAudioEndTime     time.Time
	silenceDetectedCount int
}

// The amount of time to wait for silence after the last transcript before sending an "are you still there" message
var silenceTimeoutSeconds = 10

// The number of times to send an "are you still there" message before hanging up
var silenceDetectionThreshold = 3

// this would be 6 chunks of silence
// this is roughly half the default of 700ms
var sttSilenceThresholdMs = int64(0) // 0 == disabled - int64(360)
var sttChunkSizeMs = 60

// Add constants at the top of the file after other constants
var (
	// Maximum number of chat messages to keep (excluding system prompt)
	maxChatHistorySize = 20
	// When history exceeds max, trim to this size
	targetChatHistorySize = 16
)

func NewActor(ctx context.Context, db database.Database, l calllogger.Logger, q *messagequeue.Queue, ib *audio.Buffer) (Actor, error) {
	sessionClient, err := dialogflow.NewSessionsClient(ctx)
	if err != nil {
		return nil, fmt.Errorf("unable to create dialogflow session client: %w", err)
	}
	// NOTE: We don't want to close the session until after the stream is complete
	// defer sessionClient.Close()

	sessionID := uuid.New().String() // "e99e63dc-0988-11ef-89b0-acde48001122"

	return &DialogActor{
		ctx:                 ctx,
		eventQueue:          q,
		db:                  db,
		logger:              l,
		logEvent:            log.With().Logger(),
		inboundBuffer:       ib,
		sessionClient:       sessionClient,
		sessionID:           sessionID,
		streamText:          make(chan string, 10),
		generativeAudioDone: make(chan bool, 1),
	}, nil
}

func (a *DialogActor) Start() {
	go a.processEvents()
	go a.handleStreamingText()
}

func (a *DialogActor) Stop() {
	a.endedMutex.Lock()
	defer a.endedMutex.Unlock()

	if a.ended {
		return
	}

	a.ended = true

	close(a.streamText)
	close(a.generativeAudioDone)

	a.sessionClient.Close()

	if a.transcriber != nil {
		a.logEvent.Info().Msg("disconnecting transcriber")
		if err := a.transcriber.Disconnect(context.Background()); err != nil {
			if !strings.Contains(err.Error(), "context canceled") && !strings.Contains(err.Error(), "StatusNormalClosure") && !strings.Contains(err.Error(), "use of closed network connection") {
				a.logEvent.Error().Err(err).Caller().
					Str("provider", string(a.call.Params.STTProvider)).
					Msg("transcriber.Disconnect() failed")
			}
		}
	}

	a.logEvent.Debug().Msg("DialogController stopped")
}

func (a *DialogActor) sessionPath() string {
	// REDACTED
}

func (a *DialogActor) startSilenceDetection() {
	// REDACTED
}

func (a *DialogActor) handleStreamingText() {
	defer func() {
		// Drain recieving chan before closing sending chan to avoid memory leak
		for {
			if a.streamText == nil {
				break
			}

			if _, ok := <-a.streamText; !ok {
				// channel closed
				break
			}
		}

		a.logEvent.Debug().Msg("DialogController handleStreamingText() closed")
	}()

	go a.startSilenceDetection()

	for {
		if a.isEnded() {
			return
		}

		text, ok := <-a.streamText
		if !ok {
			// channel closed
			return
		}

		// Update last transcript time
		a.lastTranscriptTime = time.Now()

		a.call.Context.Transcript.AddSegment(models.TranscriptSpeakerProspect, text)

		if a.silenceDetectedCount > 0 {
			a.silenceDetectedCount = 0

			intent, err := a.getIqflowIntent(text)
			if err != nil {
				a.logEvent.Error().Err(err).Caller().Msg("failed to get IQFlow intent")
				return
			}

			if slices.Contains(models.IQFlowHangupDispositions, intent) {
				switch intent {
				case "dnc", "profanity":
					a.call.Disposition = models.CallDispositionDNC
				case "voicemail":
					a.call.Disposition = models.CallDispositionAnsweringMachine
				case "honey pot":
					a.call.Disposition = models.CallDispositionHoneypot
				default:
					a.call.Disposition = models.CallDisposition(intent)
				}

				a.eventQueue.Write(models.Event{
					Event: models.EventVoiceHangup,
				})
				return
			}

			// repeat last question
			a.playQuestions(false, a.convo.CurrentQuestion)

		} else if a.convo.CurrentAgent == models.ConversationAgentNameOpener {
			switch a.convo.IntentProvider {
			// case models.IntentProviderDialogflow:
			//   a.detectIntentDialogflow(text)
			default:
				a.detectIntentIQFlow(text)
			}
		} else if a.convo.CurrentAgent == models.ConversationAgentNameFronter {
			a.detectGenerative(text)
		} else if a.convo.CurrentAgent == models.ConversationAgentNameCloser {
			a.detectRealtime(text)
		}

		if a.isEnded() {
			return
		}

		if a.transcriber != nil {
			a.streamConnected = false

			if err := a.transcriber.Reconnect(a.ctx); err != nil {
				a.logEvent.Error().Err(err).Caller().
					Str("provider", string(a.call.Params.STTProvider)).
					Msg("transcriber.Reconnect() failed")

				if strings.Contains(err.Error(), "Insufficient funds") {
					a.call.Disposition = models.CallDispositionAssemblyInsufficientFunds
					a.eventQueue.Write(models.Event{
						Event: models.EventVoiceHangup,
					})
					return
				}

				continue
			}

			a.streamConnected = true
		}
	}
}

func (a *DialogActor) detectIntentDialogflow(transcription string) {
	// REDACTED
}

func (a *DialogActor) getIqflowIntent(transcription string) (string, error) {
	// REDACTED
}

func (a *DialogActor) detectIntentIQFlow(transcription string) {
	// REDACTED
}

func (a *DialogActor) handleIntent(intentName string) {
	// REDACTED
}

func (a *DialogActor) nextIntent() {
	// REDACTED
}

func (a *DialogActor) detectGenerative(text string) {
	// REDACTED
}

func (a *DialogActor) getOpenAiClient() *openai.Client {
	// REDACTED
}

func (a *DialogActor) nextGenerative() {
	// REDACTED
}

func (a *DialogActor) playQuestions(silenceDetected bool, questions ...*models.ConversationQuestion) {
	// REDACTED
}

func (a *DialogActor) detectRealtime(text string) {
	// REDACTED
}

func (a *DialogActor) nextRealtime(res *models.RealtimeResponse) {
	// REDACTED
}

func (a *DialogActor) generateAudio(text string) {
	// REDACTED
}

// replaceTokens replaces tokens in the format {tokenname} or {{tokenname}} with values from prospect data or defaults
// Supports both single and double brace notation for backward compatibility
func (a *DialogActor) replaceTokens(text string, defaults map[string]string) string {
	// REDACTED
}

// replaceToken handles the actual token replacement logic
func (a *DialogActor) replaceToken(match string, defaults map[string]string) string {
	// REDACTED
}

func (a *DialogActor) handleTransfer(q *models.ConversationQuestion, scorecardID string, overrides, dataMappings []map[string]any, data map[string]any) {
	// REDACTED
}

func (a *DialogActor) doTransfer(scorecardID string, dataMappings []map[string]any, answers map[string]models.PretransferEvalAnswer, reqData map[string]any, transferTo string) {
	// REDACTED
}

func (a *DialogActor) isEnded() bool {
	a.endedMutex.Lock()
	defer a.endedMutex.Unlock()

	return a.ended
}

func (a *DialogActor) logBotInteraction(text string) {
	// REDACTED
}

func (a *DialogActor) logPreTransferInteraction() {
	// REDACTED
}

func (a *DialogActor) processEvents() {
	events := a.eventQueue.Subscribe("dialog", []models.EventType{
		models.EventStreamStart,
		models.EventHumanDetected,
		models.EventVoiceGenerateAudioDone,
		models.EventVoiceHangup,
		models.EventVoiceTransfer,
	})
	defer func() {
		a.eventQueue.Unsubscribe(events)

		if a.transcriber != nil {
			a.logEvent.Info().Msg("disconnecting transcriber")
			if err := a.transcriber.Disconnect(context.Background()); err != nil {
				if !strings.Contains(err.Error(), "context canceled") && !strings.Contains(err.Error(), "StatusNormalClosure") && !strings.Contains(err.Error(), "use of closed network connection") {
					a.logEvent.Error().Err(err).Caller().
						Str("provider", string(a.call.Params.STTProvider)).
						Msg("transcriber.Disconnect() failed")
				}
			}
		}
	}()

	for {
		select {
		case <-a.ctx.Done():
			return
		case e, ok := <-events:
			if !ok {
				// channel closed
				return
			}
			if a.isEnded() {
				return
			}

			a.logEvent.Debug().
				Str("event", string(e.Event)).
				Interface("data", e.Data).
				Msg("dialogcontroller recv event")

			switch e.Event {
			case models.EventStreamStart:
				data := e.Data.(models.StreamStartData)
				a.call = data.Call

				a.logEvent = a.logEvent.With().Str("callSid", a.call.Params.CallSID).Logger()

				if a.call.Params.ConversationID != "" {
					convo, err := a.db.Conversations().GetByID(a.ctx, a.call.Params.ConversationID)
					if err != nil {
						a.logEvent.Error().Err(err).Msg("db.Conversations().GetByID() failed")

						a.eventQueue.Write(models.Event{
							Event: models.EventVoiceHangup,
						})
						return
					}

					convo.CurrentAgent = models.ConversationAgentNameOpener

					a.convo = convo

					if a.convo.HasGenerativeTTSQuestion() {
						if err := a.fetchProspectData(); err != nil {
							a.logEvent.Error().Err(err).Msg("failed to fetch prospect data")
						}
					}
				}

			case models.EventHumanDetected:
				if a.convo == nil {
					a.logEvent.Error().Msg("missing dialog conversation")
					return
				}
				if a.convo.StartNode == "" {
					a.logEvent.Error().Msg("missing dialog start node")
					return
				}

				a.convo.CurrentNode = a.convo.StartNode
				node := a.convo.GetCurrentNode()

				if node == nil {
					a.logEvent.Error().Msg("dialog start node not found")
					return
				}

				a.call.Context.Dialog.Conversation = a.convo
				a.call.Disposition = models.CallDispositionConversationStarted

				handleTranscript := func(transcript string) {
					if a.isEnded() {
						return
					}
					a.streamText <- transcript
				}

				switch a.call.Params.STTProvider {
				case models.STTProviderAssemblyAI_V2:
					transcriber, err := NewAssemblyAIV2Transcriber(a.ctx, a.logEvent, sttSilenceThresholdMs, handleTranscript)
					if err != nil {
						a.logEvent.Error().Err(err).
							Str("provider", string(a.call.Params.STTProvider)).
							Msg("failed to create transcriber client")

						if strings.Contains(err.Error(), "Insufficient funds") {
							a.eventQueue.Write(models.Event{
								Event: models.EventVoiceHangup,
							})
							return
						}

						continue
					}

					a.transcriber = transcriber
					a.streamConnected = true

				case models.STTProviderNone, models.STTProviderAssemblyAI_V3:
					transcriber, err := NewAssemblyAIV3Transcriber(a.ctx, a.logEvent, a.call.Params.CallSID, sttSilenceThresholdMs, handleTranscript)
					if err != nil {
						a.logEvent.Error().Err(err).
							Str("provider", string(a.call.Params.STTProvider)).
							Msg("failed to create transcriber client")

						if strings.Contains(err.Error(), "Insufficient funds") {
							a.eventQueue.Write(models.Event{
								Event: models.EventVoiceHangup,
							})
							return
						}

						continue
					}

					a.transcriber = transcriber
					a.streamConnected = true

				default:
					a.logEvent.Error().Msg("unsupported STT provider")
					a.eventQueue.Write(models.Event{
						Event: models.EventVoiceHangup,
					})
					return
				}

				go a.processStreamingAudio()

				a.call.Context.Dialog.UnixMsStart = time.Now().UnixMilli()
				// Initialize silence detection times
				a.lastTranscriptTime = time.Now()
				a.lastAudioEndTime = time.Now()

				if callbackURL, _ := node.Data["recording_callback_url"].(string); callbackURL != "" {
					a.eventQueue.Write(models.Event{
						Event: models.EventVoiceRecordingStart,
						Data: models.VoiceRecordingStartData{
							CallbackURL: callbackURL,
						},
					})
				}

				a.playQuestions(false, &node.ConversationQuestion)

			case models.EventVoiceGenerateAudioDone:
				a.logEvent.Debug().Msg("EventVoiceGenerateAudioDone")
				a.generativeAudioDone <- true

			case models.EventVoiceHangup, models.EventVoiceTransfer:
				if a.call != nil && a.call.Context.Dialog.UnixMsStart > 0 {
					a.call.Context.Dialog.UnixMsEnd = time.Now().UnixMilli()
				}
				a.Stop()
				// Hangup and Transfer actions caught by voice actor
			}
		}
	}
}

type fetchProspectDataResponse struct {
	Prospect map[string]string `json:"prospect"`
}

func (a *DialogActor) fetchProspectData() error {
	// REDACTED
}

func (a *DialogActor) processStreamingAudio() {
	audioChunks := a.inboundBuffer.Subscribe(sttChunkSizeMs)
	defer a.inboundBuffer.Unsubscribe(audioChunks)

	for {
		if a.isEnded() {
			return
		}

		rawAudio, ok := <-audioChunks
		if !ok {
			// channel closed
			return
		}

		if a.transcriber == nil {
			continue
		}

		if !a.streamConnected {
			// hold on to the audio buffer while we reconnect to Assembly
			a.logEvent.Warn().Msg("stream not connected, holding on to audio buffer")
			continue
		}

		if err := a.transcriber.Send(a.ctx, rawAudio); err != nil {
			a.logEvent.Error().Err(err).Caller().
				Str("provider", string(a.call.Params.STTProvider)).
				Msg("failed to send audio chunk to transcriber")
		}

		if a.isEnded() {
			return
		}
	}
}

// Add this new method before the manageChatHistorySize method
func (a *DialogActor) validateCloserConfig(c *models.ConversationRealtimeAgent) error {
	// REDACTED
}

func (a *DialogActor) manageChatHistorySize() {
	if len(a.call.Context.ChatHistory) <= maxChatHistorySize+1 { // +1 for system prompt
		return
	}

	// Keep system prompt (first message) and trim the rest
	systemPrompt := a.call.Context.ChatHistory[0]
	recentMessages := a.call.Context.ChatHistory[len(a.call.Context.ChatHistory)-targetChatHistorySize:]

	a.call.Context.ChatHistory = append([]openai.ChatCompletionMessage{systemPrompt}, recentMessages...)

	a.logEvent.Debug().
		Int("previousSize", len(a.call.Context.ChatHistory)+maxChatHistorySize-targetChatHistorySize).
		Int("newSize", len(a.call.Context.ChatHistory)).
		Msg("trimmed chat history to prevent memory issues")
}

func (a *DialogActor) sanitizeUserInput(text string) string {
	// Trim whitespace
	text = strings.TrimSpace(text)

	// Limit input length to prevent excessively long prompts
	maxInputLength := 1000
	if len(text) > maxInputLength {
		a.logEvent.Warn().Int("originalLength", len(text)).
			Int("maxLength", maxInputLength).
			Msg("truncating excessively long user input")
		text = text[:maxInputLength]
	}

	// Remove control characters except newlines and tabs
	cleaned := strings.Map(func(r rune) rune {
		if unicode.IsControl(r) && r != '\n' && r != '\t' {
			return -1
		}
		return r
	}, text)

	// Replace multiple consecutive whitespace with single space
	re := regexp.MustCompile(`\s+`)
	cleaned = re.ReplaceAllString(cleaned, " ")

	// Final trim
	cleaned = strings.TrimSpace(cleaned)

	// Log if significant changes were made
	if cleaned != text {
		a.logEvent.Debug().
			Str("original", text).
			Str("sanitized", cleaned).
			Msg("sanitized user input")
	}

	return cleaned
}

// handleThinkingAudio checks the thinking audio configuration and triggers appropriate audio
// Returns true if thinking audio was triggered, false otherwise
func (a *DialogActor) handleThinkingAudio() bool {
	// REDACTED
}

// getTestVariables returns the test variables for the current agent as fallback defaults
func (a *DialogActor) getTestVariables() map[string]string {
	// REDACTED
}
