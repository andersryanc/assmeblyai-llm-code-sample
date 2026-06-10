package dialog

import (
	"context"
	"fmt"
	"os"
	"strings"

	aai "github.com/AssemblyAI/assemblyai-go-sdk"
	"github.com/rs/zerolog"
)

type Transcriber interface {
	// Connect(ctx context.Context) error
	Disconnect(ctx context.Context) error
	Reconnect(ctx context.Context) error
	Send(ctx context.Context, sample []byte) error
}

type AssemblyAIV2 struct {
	client             *aai.RealTimeClient
	sessionID          string
	logger             zerolog.Logger
	silenceThresholdMs int64
}

func NewAssemblyAIV2Transcriber(ctx context.Context, logger zerolog.Logger, silenceThresholdMs int64, handleTranscript func(text string)) (*AssemblyAIV2, error) {
	a := &AssemblyAIV2{
		logger:             logger,
		silenceThresholdMs: silenceThresholdMs,
	}

	transcriber := &aai.RealTimeTranscriber{
		OnSessionBegins: func(event aai.SessionBegins) {
			a.sessionID = event.SessionID
			logger.Debug().Str("assemblyaiSessionId", a.sessionID).
				Str("expiredAt", event.ExpiresAt).
				Msg("assemblyai_v2.SessionBegins")
		},
		// OnSessionTerminated: func(event aai.SessionTerminated) {
		// 	logger.Info().Str("assemblyaiSessionId", a.sessionID).
		// 		Msg("assemblyai_v2.SessionTerminated")
		// },
		// OnPartialTranscript: func(transcript aai.PartialTranscript) {
		// 	logger.Debug().Str("text", transcript.Text).Msg("OnPartialTranscript")
		// },
		OnFinalTranscript: func(transcript aai.FinalTranscript) {
			logger.Debug().Str("assemblyaiSessionId", a.sessionID).
				Str("text", transcript.Text).
				Msg("assemblyai_v2.FinalTranscript")

			handleTranscript(transcript.Text)
		},
		OnError: func(err error) {
			// strings.Contains(err.Error(), "context canceled") ||
			// || strings.Contains(err.Error(), "use of closed network connection")
			if strings.Contains(err.Error(), "StatusNormalClosure") {
				return
			}

			logger.Error().Err(err).Caller().
				Str("assemblyaiSessionId", a.sessionID).
				Msg("assemblyai_v2.Error")
		},
	}

	a.client = aai.NewRealTimeClientWithOptions(
		aai.WithRealTimeAPIKey(os.Getenv("ASSEMBLYAI_API_KEY")),
		aai.WithRealTimeTranscriber(transcriber),
		aai.WithRealTimeSampleRate(8_000),
		aai.WithRealTimeEncoding(aai.RealTimeEncodingPCMMulaw),
	)

	if err := a.client.Connect(ctx); err != nil {
		return nil, err
	}

	// a.logger.Info().Msg("assemblyai_v2.NewTranscriber: connected successfully")

	if silenceThresholdMs > 0 {
		a.client.SetEndUtteranceSilenceThreshold(ctx, silenceThresholdMs)
	}

	return a, nil
}

func (a *AssemblyAIV2) Disconnect(ctx context.Context) error {
	err := a.client.Disconnect(ctx, false)
	if err != nil {
		a.logger.Error().Err(err).Caller().
			Str("assemblyaiSessionId", a.sessionID).
			Msg("assemblyai_v2.Disconnect: failed to disconnect")
		return err
	}

	// a.logger.Info().Str("assemblyaiSessionId", a.sessionID).
	// 	Msg("assemblyai_v2.Disconnect: disconnected successfully")

	return nil
}

func (a *AssemblyAIV2) Reconnect(ctx context.Context) error {
	if err := a.Disconnect(ctx); err != nil {
		if strings.Contains(err.Error(), "context canceled") || strings.Contains(err.Error(), "StatusNormalClosure") || strings.Contains(err.Error(), "use of closed network connection") {
			return fmt.Errorf("failed to disconnect: %w", err)
		}
	}

	if err := a.client.Connect(ctx); err != nil {
		return fmt.Errorf("failed to connect: %w", err)
	}

	// a.logger.Info().Str("previousAssemblyaiSessionId", a.sessionID).
	// 	Msg("assemblyai_v2.Reconnect: connected successfully")

	if a.silenceThresholdMs > 0 {
		a.client.SetEndUtteranceSilenceThreshold(ctx, a.silenceThresholdMs)
	}

	return nil
}

func (a *AssemblyAIV2) Send(ctx context.Context, sample []byte) error {
	if err := a.client.Send(ctx, sample); err != nil {
		a.logger.Error().Err(err).Caller().
			Str("assemblyaiSessionId", a.sessionID).
			Msg("assemblyai_v2.Send: failed to send sample")
		return err
	}

	return nil
}
