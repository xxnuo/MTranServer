import { Request, Response, NextFunction } from 'express';
import { getConfig } from '@/config/index.js';

export class UnauthorizedError extends Error {
  status = 401;

  constructor(message = 'Unauthorized') {
    super(message);
    this.name = 'UnauthorizedError';
  }
}

export interface TokenExtractionOptions {
  authPrefixes?: string[];
  allowRawAuth?: boolean;
  allowQueryApiToken?: boolean;
  allowQueryToken?: boolean;
  allowHeaderXApiToken?: boolean;
}

const DEFAULT_AUTH_PREFIXES = ['Bearer '];

export function extractAuthHeaderToken(
  authorization: string | undefined,
  prefixes: string[] = DEFAULT_AUTH_PREFIXES,
  allowRawAuth = false
): string {
  if (!authorization) return '';
  for (const prefix of prefixes) {
    if (authorization.startsWith(prefix)) {
      return authorization.slice(prefix.length);
    }
  }
  return allowRawAuth ? authorization : authorization.replace('Bearer ', '');
}

export function extractRequestToken(
  request: Request,
  options: TokenExtractionOptions = {}
): string {
  const {
    authPrefixes = DEFAULT_AUTH_PREFIXES,
    allowRawAuth = false,
    allowQueryApiToken = true,
    allowQueryToken = true,
    allowHeaderXApiToken = true,
  } = options;

  const authHeader = typeof request.headers['authorization'] === 'string'
    ? request.headers['authorization']
    : undefined;
  const headerToken = extractAuthHeaderToken(authHeader, authPrefixes, allowRawAuth);
  const queryApiToken = allowQueryApiToken ? (request.query.api_token as string) : undefined;
  const queryToken = allowQueryToken ? (request.query.token as string) : undefined;
  const xApiToken = allowHeaderXApiToken ? (request.headers['x-api-token'] as string) : undefined;

  return headerToken || queryApiToken || queryToken || xApiToken || '';
}

export function verifyApiToken(
  token: string,
  expectedToken: string = getConfig().apiToken
): boolean {
  if (!expectedToken) return true;
  return token === expectedToken;
}

export function assertTokenInputs(
  authorization?: string,
  queryToken?: string,
  options: TokenExtractionOptions = {}
): void {
  const expectedToken = getConfig().apiToken;
  if (!expectedToken) return;

  const {
    authPrefixes = DEFAULT_AUTH_PREFIXES,
    allowRawAuth = false,
    allowQueryToken = false,
  } = options;

  const token = extractAuthHeaderToken(authorization, authPrefixes, allowRawAuth)
    || (allowQueryToken ? queryToken || '' : '');

  if (token !== expectedToken) {
    throw new UnauthorizedError();
  }
}

export function auth(apiToken: string) {
  return (req: Request, res: Response, next: NextFunction) => {
    if (!apiToken) {
      next();
      return;
    }

    const token = extractRequestToken(req, { allowQueryToken: false });

    if (token !== apiToken) {
      res.status(401).json({ error: 'Unauthorized' });
      return;
    }

    next();
  };
}

export function expressAuthentication(
  request: Request,
  securityName: string,
  _scopes?: string[]
): Promise<any> {
  if (securityName === 'api_token') {
    const apiToken = getConfig().apiToken;

    if (!apiToken) {
      return Promise.resolve();
    }

    const token = extractRequestToken(request);

    if (token === apiToken) {
      return Promise.resolve();
    } else {
      return Promise.reject(new UnauthorizedError());
    }
  }

  return Promise.reject(new Error('Unknown security name'));
}
