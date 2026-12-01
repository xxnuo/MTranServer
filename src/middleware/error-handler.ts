import { Request, Response, NextFunction } from 'express';
import * as logger from '@/logger/index.js';

export function errorHandler() {
  return (err: any, req: Request, res: Response, next: NextFunction) => {
    const requestId = req.id || '-';
    const status = err?.status || err?.statusCode || 500;
    const isPayloadTooLarge = err?.type === 'entity.too.large' || status === 413;
    const isBadJson = err?.type === 'entity.parse.failed';

    if (status === 401) {
      logger.warn(`[${requestId}] Unauthorized`);
    } else if (isPayloadTooLarge) {
      logger.warn(`[${requestId}] Payload Too Large: ${err?.message || 'Request body exceeds limit'}`);
    } else if (isBadJson) {
      logger.warn(`[${requestId}] Invalid JSON: ${err?.message || 'Malformed JSON body'}`);
    } else {
      logger.error(`[${requestId}] Unhandled Error: ${err?.message}`, err);
    }

    if (res.headersSent) {
      return next(err);
    }

    if (status === 401) {
      res.status(401).json({ error: 'Unauthorized', requestId });
      return;
    }

    if (isPayloadTooLarge) {
      res.status(413).json({
        error: 'Payload Too Large',
        message: err?.message || 'Request body exceeds configured limit',
        requestId,
      });
      return;
    }

    if (isBadJson || status === 400) {
      res.status(400).json({
        error: 'Bad Request',
        message: isBadJson ? 'Invalid JSON payload' : err?.message,
        requestId,
      });
      return;
    }

    res.status(500).json({
      error: 'Internal Server Error',
      message: process.env.NODE_ENV === 'production' ? 'An unexpected error occurred' : err?.message,
      requestId,
    });
  };
}
